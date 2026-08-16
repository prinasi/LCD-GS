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

import json
import torch
from argparse import ArgumentParser

def evaluate(model_paths):
    print("")

    for scene_dir in model_paths:
        metrics_path = f"{scene_dir}/metrics_summary.json"
        try:
            with open(metrics_path, encoding="utf-8") as fp:
                metrics = json.load(fp)
        except Exception:
            print("Unable to read metrics for model", scene_dir)
            continue

        print("Scene:", scene_dir)
        print("  Representation:", metrics.get("representation", "N/A"))
        print("  Activation   :", metrics.get("activation", "N/A"))
        print("  PSNR         : {:>12.7f}".format(float(metrics.get("psnr", float("nan")))))
        print("  SSIM         : {:>12.7f}".format(float(metrics.get("ssim", float("nan")))))
        print("  LPIPS        : {:>12.7f}".format(float(metrics.get("lpips", float("nan")))))
        print("  FPS          : {:>12.4f}".format(float(metrics.get("fps", float("nan")))))
        print("")

        with open(f"{scene_dir}/results.json", 'w', encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2, sort_keys=True)
            fp.write("\n")

if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str, default=[])
    args = parser.parse_args()
    evaluate(args.model_paths)
