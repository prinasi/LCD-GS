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

import torch


def mse(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)


def psnr(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    assert torch.all(img1 <= 1.0) and torch.all(img1 >= 0.0), "img1 should be in [0, 1]"
    assert torch.all(img2 <= 1.0) and torch.all(img2 >= 0.0), "img2 should be in [0, 1]"
    l2 = mse(img1, img2)
    return 20 * torch.log10(1.0 / torch.sqrt(l2))


def time2file_name(time):
    year = time[0:4]
    month = time[5:7]
    day = time[8:10]
    hour = time[11:13]
    minute = time[14:16]
    second = time[17:19]
    time_filename = year + '_' + month + '_' + day + '_' + hour + '_' + minute + '_' + second
    return time_filename


def min_max_norm(tensor, normalize=True):
    if normalize:
        img = (tensor - tensor.min()) / (tensor.max() - tensor.min())
    return img
