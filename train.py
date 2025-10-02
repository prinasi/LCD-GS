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
from lpipsPyTorch import lpips
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, gen_log
from tqdm import tqdm
from utils.image_utils import psnr, time2file_name, rgb_to_luminance # , min_max_norm
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import datetime
import yaml
import time
import imageio

tonemap = lambda x : torch.log(x * 5000 + 1 ) / torch.log(torch.tensor(5000.0 + 1.0))


# 训练函数,输入的第一个参数就包含 dataset 
def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    exp_logger, log_path = prepare_output_and_logger(dataset)
    exp_logger.info("Training parameters: {}".format(vars(opt)))
    exp_logger.info("Pipeline parameters: {}".format(vars(pipe)))

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, exp_logger, load_path = args.load_path)   
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    if args.test_only:
        with torch.no_grad():
            exp_logger.info("\n[TESTING ONLY]")
            video_inference(0, scene, render, (pipe, background))
            testing_report(exp_logger, [0], scene, render, (pipe, background), log_path)
            exit()
    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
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
        render_pkg_hdr = render(viewpoint_cam, gaussians, pipe, bg, iteration = iteration)

        image_hdr_raw = render_pkg_hdr["render"]
        viewspace_point_tensor, visibility_filter, radii = render_pkg_hdr["viewspace_points"], render_pkg_hdr["visibility_filter"], render_pkg_hdr["radii"]
        image_hdr = torch.clamp(image_hdr_raw / torch.max(image_hdr_raw), 0.0, 1.0)
        image_hdr = tonemap(image_hdr)

        # Loss
        gt_image_hdr = viewpoint_cam.hdr_image.cuda()

        Ll1_hdr = l1_loss(image_hdr, tonemap(gt_image_hdr))
        loss_hdr = (1.0 - opt.lambda_dssim) * Ll1_hdr + opt.lambda_dssim * (1.0 - ssim(image_hdr, tonemap(gt_image_hdr)))
        
        image_hdr_lum = rgb_to_luminance(image_hdr_raw)
        gt_image_hdr_lum = rgb_to_luminance(gt_image_hdr)
        Ll1_lum = l1_loss(image_hdr_lum, gt_image_hdr_lum)
        loss_lum = (1.0 - opt.lambda_dssim) * Ll1_lum + opt.lambda_dssim * (1.0 - ssim(image_hdr_lum, gt_image_hdr_lum))
        
        loss = loss_hdr + loss_lum
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            if (iteration in testing_iterations):
                video_inference(iteration, scene, render, (pipe, background))
            training_report(exp_logger, iteration, Ll1_hdr, loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background), log_path)
            if (iteration in saving_iterations):
                exp_logger.info("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                exp_logger.info("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")


def prepare_output_and_logger(args):    
    if not args.model_path:
        date_time = str(datetime.datetime.now())
        date_time = time2file_name(date_time)
        args.model_path = os.path.join("./output/", args.method, args.scene, date_time)
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Logger
    exp_logger = gen_log(args.model_path)
    log_path = args.model_path
    return exp_logger, log_path


def testing_report(exp_logger, iteration, scene: Scene, renderFunc, renderArgs, log_path):
    validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},)
    for config in validation_configs:
        if config['cameras'] and len(config['cameras']) > 0:
            # hdr
            psnr_test_hdr = 0.0
            ssim_test_hdr = 0.0
            lpips_test_hdr = 0.0

            # 记录测试的时间
            time_cost = 0.0

            for viewpoint in tqdm(config['cameras']):
                time_start = time.time()
                image_hdr_raw = renderFunc(viewpoint, scene.gaussians, *renderArgs, iteration = iteration)["render"]
                time_end = time.time()
                time_cost += time_end - time_start

                image_hdr = torch.clamp(image_hdr_raw / torch.max(image_hdr_raw), 0.0, 1.0)
                image_hdr = tonemap(image_hdr)

                gt_image_hdr = torch.clamp(viewpoint.hdr_image.to("cuda"), 0.0, 1.0)

                psnr_test_hdr += psnr(image_hdr, tonemap(gt_image_hdr)).mean().double()
                ssim_test_hdr += ssim(image_hdr, tonemap(gt_image_hdr)).mean().double()
                lpips_test_hdr += lpips(image_hdr, tonemap(gt_image_hdr), net_type='alex').mean().double()

                align_debug_path = os.path.join(log_path, 'test_set_vis', str(iteration))
                align_debug_path_hdr = os.path.join(align_debug_path, 'hdr')

                os.makedirs(align_debug_path,exist_ok=True)
                os.makedirs(align_debug_path_hdr,exist_ok=True)

                # save_image(min_max_norm(image_hdr), os.path.join(align_debug_path_hdr, 'render_{}_hdr.png'.format(viewpoint.image_name)))
                imageio.imwrite(os.path.join(align_debug_path_hdr, 'render_{}_hdr.exr'.format(viewpoint.image_name)), image_hdr_raw.permute(1, 2, 0).cpu().numpy())
                # save_image(min_max_norm(gt_image_hdr), os.path.join(align_debug_path_hdr, 'gt_{}_hdr.png'.format(viewpoint.image_name)))
        
            psnr_test_hdr /= len(config['cameras'])
            ssim_test_hdr /= len(config['cameras'])
            lpips_test_hdr /= len(config['cameras'])

            exp_logger.info("[ITER {}] HDR Evaluating {}: PSNR {}, SSIM {}, LPIPS {}".format(iteration, config['name'], psnr_test_hdr, ssim_test_hdr, lpips_test_hdr))
            exp_logger.info("[ITER {}] Time cost: {} s, Test speed: {} fps".format(iteration, time_cost, len(config['cameras']) / time_cost))


def training_report(exp_logger, iteration, Ll1_hdr, loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, log_path):
    if exp_logger and (iteration == 0 or (iteration) % 100 == 0):
        exp_logger.info(f"Iter:{iteration}, HDR L1 loss={Ll1_hdr.item():.4g}, Total loss={loss.item():.4g}, Time:{int(elapsed)}")

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        testing_report(exp_logger, iteration, scene, renderFunc, renderArgs, log_path)
        torch.cuda.empty_cache()


def video_inference(iteration, scene: Scene, renderFunc, renderArgs):
    save_folder = os.path.join(scene.model_path,"videos")
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)  # makedirs 
        print('videos is in :', save_folder)
    torch.cuda.empty_cache()
    config = ({'name': 'test', 'cameras': scene.getSpiralCameras()})
    if config['cameras'] and len(config['cameras']) > 0:
        img_frames = []
        print("Generating Video using", len(config['cameras']), "different view points")
        for viewpoint in config['cameras']:
            render_out = renderFunc(viewpoint, scene.gaussians, iteration=iteration, *renderArgs)
            rgb = render_out["render"]
            image = tonemap(torch.clamp(rgb / rgb.max(), 0.0, 1.0))
            image = image.detach().cpu().permute(1, 2, 0).numpy()
            image = (image * 255).round().astype('uint8')
            img_frames.append(image)    
        # Img to Numpy
        imageio.mimwrite(os.path.join(save_folder, "video_rgb_{}.mp4".format(iteration)), img_frames, fps=30, quality=8)
        print("\n[ITER {}] Video Save Done!".format(iteration))
    torch.cuda.empty_cache()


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
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[1000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[1000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--gpu_id", default="7", help="gpu to use")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # 读取配置文件
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # 使用配置文件中的参数来设置OptimizationParams对象的属性
    for key, value in config.items():
        setattr(args, key, value)

    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
