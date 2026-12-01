import os
import sys
import time
import yaml
import torch
import pyexr
import torchvision
from argparse import ArgumentParser
from tqdm import tqdm

from arguments import (
    ModelParams,
    OptimizationParams,
    PipelineParams,
    apply_config_overrides,
    cli_override_keys,
    read_saved_model_args,
    resolve_activation,
    resolve_representation,
)
from gaussian_renderer import render
from lpipsPyTorch import lpips
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import mse, psnr
from utils.loss_utils import ssim
from utils.metrics_utils import write_metrics_summary


def tonemap(x: torch.Tensor, mu: float = 5000.0) -> torch.Tensor:
    assert torch.all(x >= 0), "Input to tonemap must be non-negative"
    return torch.log1p(x * mu) / torch.log1p(torch.tensor(mu, device=x.device))


def tonemap_pair(image_hdr_raw: torch.Tensor, gt_image_hdr: torch.Tensor):
    gt_image_hdr = gt_image_hdr.to("cuda")
    if gt_image_hdr.max() > 1.0:
        image_hdr = tonemap(image_hdr_raw / image_hdr_raw.max())
        gt_image_hdr = tonemap(gt_image_hdr / gt_image_hdr.max())
    else:
        image_hdr = tonemap(torch.clamp(image_hdr_raw, 0.0, 1.0))
        gt_image_hdr = tonemap(torch.clamp(gt_image_hdr, 0.0, 1.0))
    return image_hdr, gt_image_hdr


def hdr_fidelity(image, gt, perceptual=True):
    """Metrics under one exposure for both images, divided by the target peak when it exceeds 1.

    The luminance and chromaticity terms follow the LCD-GS split: L = R+G+B and chi = RGB / L.
    Chromaticity is the RGB angle in degrees over pixels brighter than 1e-3 of the target peak,
    where the direction of the RGB vector is meaningful.
    """
    gt = gt.to(image.device)
    scale = gt.max().clamp_min(1.0)
    image, gt = image / scale, gt / scale
    mapped, mapped_gt = tonemap(image), tonemap(gt)
    lum, lum_gt = image.sum(0, keepdim=True), gt.sum(0, keepdim=True)
    # L <= 3 after scaling, so divide by 3 to keep the PSNR peak at 1.
    lum_mse = mse(tonemap(lum / 3), tonemap(lum_gt / 3))
    mask = lum_gt[0] > 1e-3 * lum_gt.max()
    cosine = torch.nn.functional.cosine_similarity(image, gt, dim=0, eps=1e-12)[mask]
    angle = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
    psnr_shared = (-10 * mse(mapped, mapped_gt).log10()).mean().item()
    if not perceptual:
        return {"psnr_shared_exposure": psnr_shared}
    return {
        "psnr_shared_exposure": psnr_shared,
        "ssim_shared_exposure": ssim(mapped, mapped_gt).mean().item(),
        "lpips_shared_exposure": lpips(mapped.clamp(0, 1), mapped_gt, net_type='alex').mean().item(),
        "psnr_luminance": (-10 * lum_mse.log10()).mean().item(),
        "chroma_angle_deg": angle.mean().item(),
    }


def mean_fidelity(samples):
    return {key: sum(s[key] for s in samples) / len(samples) for key in samples[0]}


def evaluate_scene(dataset, pipeline, iteration, skip_render_save, fps_warmup, fps_repeats, fps_views):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, representation=dataset.representation, activation=dataset.activation,
                                  chroma_norm=dataset.chroma_norm)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        test_cameras = scene.getTestCameras()
        if not test_cameras:
            raise ValueError("No test cameras found. Did you forget to pass --eval during training?")

        align_debug_path = os.path.join(dataset.model_path, "test_set_vis", str(scene.loaded_iter))
        os.makedirs(align_debug_path, exist_ok=True)

        psnr_test_hdr = 0.0
        fidelity = {}
        ssim_test_hdr = 0.0
        lpips_test_hdr = 0.0
        saved_first_render = False

        for viewpoint in tqdm(test_cameras, desc="Evaluating test set"):
            image_hdr_raw = render(viewpoint, scene.gaussians, pipeline, background, iteration=scene.loaded_iter)["render"]
            image_hdr, gt_image_hdr = tonemap_pair(image_hdr_raw, viewpoint.original_image)

            psnr_test_hdr += psnr(image_hdr, gt_image_hdr).mean().double()
            # One exposure for both images, so brightness errors stay visible.
            fidelity[viewpoint.image_name] = hdr_fidelity(image_hdr_raw, viewpoint.original_image)
            ssim_test_hdr += ssim(image_hdr, gt_image_hdr).mean().double()
            lpips_test_hdr += lpips(image_hdr, gt_image_hdr, net_type='alex').mean().double()

            if not skip_render_save:
                pyexr.write(
                    os.path.join(align_debug_path, f"{viewpoint.image_name}.exr"),
                    image_hdr_raw.permute(1, 2, 0).cpu().numpy() * dataset.max_radiance,
                )
            elif not saved_first_render:
                preview_path = os.path.join(dataset.model_path, "test", f"ours_{scene.loaded_iter}", "renders")
                os.makedirs(preview_path, exist_ok=True)
                torchvision.utils.save_image(
                    torch.clamp(image_hdr_raw, min=0.0),
                    os.path.join(preview_path, "00000.png"),
                )
                saved_first_render = True

        psnr_test_hdr /= len(test_cameras)
        ssim_test_hdr /= len(test_cameras)
        lpips_test_hdr /= len(test_cameras)
        # Training views expose overfitting of the angular coefficients.
        train_fidelity = [
            hdr_fidelity(render(v, scene.gaussians, pipeline, background, iteration=scene.loaded_iter)["render"],
                         v.original_image, perceptual=False) for v in scene.getTrainCameras()]

        benchmark_views = test_cameras[: min(len(test_cameras), fps_views)]
        if not benchmark_views:
            raise ValueError("No views available for FPS benchmarking")

        for _ in range(max(fps_warmup, 0)):
            for viewpoint in benchmark_views:
                render(viewpoint, scene.gaussians, pipeline, background, iteration=scene.loaded_iter)
        torch.cuda.synchronize()

        repeat_times = []
        for _ in range(max(fps_repeats, 1)):
            torch.cuda.synchronize()
            time_start = time.perf_counter()
            for viewpoint in benchmark_views:
                render(viewpoint, scene.gaussians, pipeline, background, iteration=scene.loaded_iter)
            torch.cuda.synchronize()
            repeat_times.append(time.perf_counter() - time_start)

        total_frames = len(benchmark_views)
        fps_samples = [total_frames / sample_time for sample_time in repeat_times if sample_time > 0]
        avg_render_time = sum(repeat_times) / len(repeat_times)
        fps_mean = sum(fps_samples) / len(fps_samples)

        metrics = {
            "scene": dataset.scene,
            "iteration": int(scene.loaded_iter),
            "representation": dataset.representation,
            "activation": dataset.activation,
            "num_test_views": len(test_cameras),
            "psnr": float(psnr_test_hdr.item()),
            **mean_fidelity(list(fidelity.values())),
            "train_psnr_shared_exposure": mean_fidelity(train_fidelity)["psnr_shared_exposure"],
            "test_views": fidelity,
            "bytes_per_gaussian": 4 * (gaussians.get_lum.shape[1] * gaussians.uses_luminance
                                       + gaussians.get_features.shape[1] * 3 + 3 + 3 + 4 + 1),
            "sh_degree": gaussians.max_sh_degree,
            "luminance_sh_degree": gaussians.luminance_sh_degree,
            "ssim": float(ssim_test_hdr.item()),
            "lpips": float(lpips_test_hdr.item()),
            "fps": float(fps_mean),
            "fps_samples": [float(sample) for sample in fps_samples],
            "fps_num_repeats": int(max(fps_repeats, 1)),
            "fps_num_views": int(total_frames),
            "fps_warmup_passes": int(max(fps_warmup, 0)),
            "render_time_s": float(avg_render_time),
            "primitives": int(scene.gaussians.get_xyz.shape[0]),
        }
        summary_path = write_metrics_summary(dataset.model_path, metrics)

        print(
            "Result summary: PSNR {:.4f}, SSIM {:.4f}, LPIPS {:.4f}, FPS {:.2f} "
            "({} repeats, {} view(s), summary {})".format(
                metrics["psnr"],
                metrics["ssim"],
                metrics["lpips"],
                metrics["fps"],
                metrics["fps_num_repeats"],
                metrics["fps_num_views"],
                summary_path,
            )
        )


def main():
    parser = ArgumentParser(description="Evaluate a trained scene and benchmark FPS")
    model = ModelParams(parser)
    # The one-command launcher forwards its training hyperparameters during evaluation.
    OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument('--config', type=str, required=True, help='Path to the configuration file')
    parser.add_argument('--iteration', default=-1, type=int)
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--fps_warmup', type=int, default=2)
    parser.add_argument('--fps_repeats', type=int, default=5)
    parser.add_argument('--fps_views', type=int, default=8)
    parser.add_argument('--skip_render_save', action='store_true', help='Do not save full EXR test-set outputs')

    # single_train.sh forwards train.py-only options (--test_iterations, --save_iterations, ...) here too.
    # train.py has already validated them, so they are ignored instead of failing the evaluation.
    args, ignored = parser.parse_known_args(sys.argv[1:])
    if ignored:
        print("Ignoring training-only arguments: " + " ".join(ignored))
    override_keys = cli_override_keys(sys.argv[1:])

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    args = apply_config_overrides(args, config, override_keys)
    saved = read_saved_model_args(args.model_path)
    # A trained model fixes its architecture, so cfg_args wins over the command line: the launcher
    # forwards the current variant's options, which can differ from those of a reused older run.
    for field in ("representation", "activation", "chroma_norm", "sh_degree", "luminance_sh_degree", "max_radiance"):
        if field in saved:
            if field in override_keys and getattr(args, field) != saved[field]:
                print(f"Using trained {field}={saved[field]!r} from cfg_args instead of {getattr(args, field)!r}")
            setattr(args, field, saved[field])
    for field in ("resolution", "llffhold", "val_hold", "white_background"):
        if field in saved and field not in override_keys:
            setattr(args, field, saved[field])
    args.representation = resolve_representation(args)
    args.activation = resolve_activation(args)
    args.eval = True

    print("Evaluating " + args.model_path)
    print(f"Using representation={args.representation}, activation={args.activation}")

    safe_state(args.quiet)
    evaluate_scene(
        model.extract(args),
        pipeline.extract(args),
        args.iteration,
        args.skip_render_save,
        args.fps_warmup,
        args.fps_repeats,
        args.fps_views,
    )


if __name__ == '__main__':
    main()
