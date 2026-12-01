#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, gen_log
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from arguments import (
    ModelParams,
    PipelineParams,
    OptimizationParams,
    apply_config_overrides,
    cli_override_keys,
    resolve_activation,
    resolve_representation,
)
import yaml
import time
from torch.utils.tensorboard import SummaryWriter
from utils.metrics_utils import write_metrics_summary

def tonemap(x: torch.Tensor, mu: float = 5000.0) -> torch.Tensor:
    assert torch.all(x >= 0), "Input to tonemap must be non-negative"
    return torch.log1p(x * mu) / torch.log1p(torch.tensor(mu, device=x.device))


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"Expected boolean value, got {value!r}")


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from: int):
    first_iter = 0
    exp_logger, log_path = prepare_output_and_logger(dataset)

    # TensorBoard
    tb_writer = SummaryWriter(log_dir=log_path)
    exp_logger.info("Training parameters: {}".format(vars(opt)))
    exp_logger.info("Pipeline parameters: {}".format(vars(pipe)))

    opt.use_tonemap_loss = parse_bool(opt.use_tonemap_loss)
    gaussians = GaussianModel(dataset.sh_degree, representation=dataset.representation, activation=dataset.activation,
                              luminance_sh_degree=dataset.luminance_sh_degree, chroma_norm=dataset.chroma_norm)
    if not 0 <= opt.luminance_warmup_iters <= max(0, opt.iterations - 2):
        raise ValueError("luminance_warmup_iters must leave at least one joint optimizer update")
    if opt.luminance_warmup_iters and not gaussians.uses_luminance:
        raise ValueError("Luminance warmup requires the lcdgs representation")
    scene = Scene(dataset, gaussians, exp_logger, load_path=args.load_path)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
    gaussians.enforce_max_gaussians(opt.max_gaussians)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    if args.test_only:
        with torch.no_grad():
            exp_logger.info("\n[TESTING ONLY]")
            metrics = {
                "scene": dataset.scene,
                "iteration": 0,
                "representation": dataset.representation,
                "activation": dataset.activation,
                "training_time_s": 0.0,
                "training_memory_peak_mib": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
                "primitives": int(scene.gaussians.get_xyz.shape[0]),
            }
            summary_path = write_metrics_summary(log_path, metrics)
            exp_logger.info("[TESTING ONLY] Wrote training-only summary to {}".format(summary_path))
            if tb_writer is not None:
                tb_writer.flush()
                tb_writer.close()
            return

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    torch.cuda.reset_peak_memory_stats()
    training_start_time = time.perf_counter()
    progress_bar = tqdm(total=opt.iterations, initial=first_iter, desc="Training progress", dynamic_ncols=True)
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):        
        iter_start.record()
        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand(3, device="cuda") if opt.random_background else background
        luminance_only = iteration <= opt.luminance_warmup_iters
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, iteration=iteration, luminance_only=luminance_only)

        image_hdr = render_pkg["render"]
        viewspace_point_tensor, visibility_filter, radii = render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        gt_image_hdr = viewpoint_cam.original_image.to("cuda")
        if luminance_only:
            # Linear RGB sums commute with alpha compositing. Sum before tonemapping.
            image_hdr = image_hdr.sum(dim=0, keepdim=True)
            gt_image_hdr = gt_image_hdr.sum(dim=0, keepdim=True)
        if opt.use_tonemap_loss:
            image_hdr = tonemap(image_hdr)
            gt_image_hdr = tonemap(gt_image_hdr)

        Ll1_hdr = l1_loss(image_hdr, gt_image_hdr, weighted_loss=False)
        loss = (1.0 - opt.lambda_dssim) * Ll1_hdr + opt.lambda_dssim * (1.0 - ssim(image_hdr, gt_image_hdr))
        loss.backward()
        iter_end.record()

        with torch.no_grad():
            # TensorBoard: training scalars
            if tb_writer is not None:
                tb_writer.add_scalar("train/loss_total", float(loss.item()), iteration)
                tb_writer.add_scalar("train/loss_l1_hdr", float(Ll1_hdr.item()), iteration)
                tb_writer.add_scalar("train/num_points", int(gaussians.get_xyz.shape[0]), iteration)
                tb_writer.add_scalar("train/iter_time_ms", float(iter_start.elapsed_time(iter_end)), iteration)
                # Try to log optimizer LR if present
                try:
                    lr = gaussians.optimizer.param_groups[0].get("lr", None)
                    if lr is not None:
                        tb_writer.add_scalar("train/lr", float(lr), iteration)
                except Exception:
                    pass

            # Keep ordinary training status on tqdm's single, continuously-updated line.
            # Structured scalars are still available in TensorBoard; the logger is reserved
            # for infrequent events such as evaluation, checkpoints, and model saves.
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "loss": f"{ema_loss_for_log:.7f}",
                    "l1": f"{Ll1_hdr.item():.6f}",
                    "points": str(gaussians.get_xyz.shape[0]),
                    "iter_ms": f"{iter_start.elapsed_time(iter_end):.1f}",
                })
            progress_bar.update(1)

            # Log and save
            if (iteration in saving_iterations):
                exp_logger.info("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < min(opt.densify_until_iter, opt.iterations):
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold,
                        max_gaussians=opt.max_gaussians)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                exp_logger.info("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

    progress_bar.close()

    torch.cuda.synchronize()
    training_time_s = time.perf_counter() - training_start_time
    training_memory_peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    metrics = {
        "scene": dataset.scene,
        "iteration": int(opt.iterations),
        "representation": dataset.representation,
        "activation": dataset.activation,
        "training_time_s": float(training_time_s),
        "sh_degree": gaussians.max_sh_degree,
        "luminance_sh_degree": gaussians.luminance_sh_degree,
        "luminance_warmup_iters": opt.luminance_warmup_iters,
        "luminance_lr": opt.luminance_lr,
        "luminance_sh_lr": gaussians.luminance_sh_lr(opt),
        "val_hold": dataset.val_hold,
        "seed": opt.seed,
        "chroma_norm": dataset.chroma_norm,
        "training_memory_peak_mib": training_memory_peak_mib,
        "primitives": int(scene.gaussians.get_xyz.shape[0]),
    }
    summary_path = write_metrics_summary(log_path, metrics)
    exp_logger.info(
        "[FINAL] Training summary: Memory {:.1f} MiB, Training Time {:.2f} s, Primitives {} (saved to {})".format(
            metrics["training_memory_peak_mib"],
            metrics["training_time_s"],
            metrics["primitives"],
            summary_path,
        )
    )
    if tb_writer is not None:
        tb_writer.add_scalar("train/memory_peak_mib", float(metrics["training_memory_peak_mib"]), opt.iterations)
        tb_writer.add_scalar("train/time_total_s", float(metrics["training_time_s"]), opt.iterations)
        tb_writer.flush()
        tb_writer.close()


def prepare_output_and_logger(args):    
    if not args.model_path:
        raise ValueError("Output folder not specified. Please provide --model_path argument.")
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Logger
    exp_logger = gen_log(args.model_path)
    log_path = args.model_path
    return exp_logger, log_path


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument('--config', type=str, default='config/lego.yaml', help='Path to the configuration file')
    parser.add_argument("--load_path", type=str, default="", help="link to the pretrained model file")
    parser.add_argument("--test_only", action='store_true', default=False) 
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--gpu_id", default="7", help="gpu to use")
    raw_argv = sys.argv[1:]
    override_keys = cli_override_keys(raw_argv)
    args = parser.parse_args(raw_argv)
    
    os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'

    print("Optimizing scene " + args.config.split("/")[-1].split(".")[0])

    # Initialize system state (RNG)
    safe_state(args.quiet, args.seed)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # load config file
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # override hyper-parameters while preserving explicit CLI overrides
    args = apply_config_overrides(args, config, override_keys)
    args.save_iterations.append(args.iterations)
    args.representation = resolve_representation(args)
    args.activation = resolve_activation(args)
    print(f"Using representation={args.representation}, activation={args.activation}")

    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
