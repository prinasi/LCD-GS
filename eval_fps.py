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
    PipelineParams,
    apply_config_overrides,
    cli_override_keys,
    resolve_activation,
    resolve_representation,
)
from gaussian_renderer import render
from lpipsPyTorch import lpips
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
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


def evaluate_scene(dataset, pipeline, iteration, skip_render_save, fps_warmup, fps_repeats, fps_views):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, representation=dataset.representation, activation=dataset.activation)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        test_cameras = scene.getTestCameras()
        if not test_cameras:
            raise ValueError("No test cameras found. Did you forget to pass --eval during training?")

        align_debug_path = os.path.join(dataset.model_path, "test_set_vis", str(scene.loaded_iter))
        os.makedirs(align_debug_path, exist_ok=True)

        psnr_test_hdr = 0.0
        ssim_test_hdr = 0.0
        lpips_test_hdr = 0.0
        saved_first_render = False

        for viewpoint in tqdm(test_cameras, desc="Evaluating test set"):
            image_hdr_raw = render(viewpoint, scene.gaussians, pipeline, background, iteration=scene.loaded_iter)["render"]
            image_hdr, gt_image_hdr = tonemap_pair(image_hdr_raw, viewpoint.original_image)

            psnr_test_hdr += psnr(image_hdr, gt_image_hdr).mean().double()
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
            "ssim": float(ssim_test_hdr.item()),
            "lpips": float(lpips_test_hdr.item()),
            "fps": float(fps_mean),
            "fps_samples": [float(sample) for sample in fps_samples],
            "fps_num_repeats": int(max(fps_repeats, 1)),
            "fps_num_views": int(total_frames),
            "fps_warmup_passes": int(max(fps_warmup, 0)),
            "render_time_s": float(avg_render_time),
            "training_time_s": None,
            "training_memory_peak_mib": None,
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
    pipeline = PipelineParams(parser)
    parser.add_argument('--config', type=str, required=True, help='Path to the configuration file')
    parser.add_argument('--iteration', default=-1, type=int)
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--fps_warmup', type=int, default=2)
    parser.add_argument('--fps_repeats', type=int, default=5)
    parser.add_argument('--fps_views', type=int, default=8)
    parser.add_argument('--skip_render_save', action='store_true', help='Do not save full EXR test-set outputs')

    raw_argv = sys.argv[1:]
    override_keys = cli_override_keys(raw_argv)
    args = parser.parse_args(raw_argv)

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    args = apply_config_overrides(args, config, override_keys)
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
