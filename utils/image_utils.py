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


def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)


def psnr(img1, img2):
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
    # tensor range: [0, 1]
    # Conver to PIL Image and then np.array (output shape: (H, W))
    if normalize:
        img = (tensor - tensor.min()) / (tensor.max() - tensor.min())
    return img


def rgb_to_luminance(rgb_image: torch.Tensor) -> torch.Tensor:
    """
    将形状为 [3, H, W] 的RGB图像转换为亮度图（灰度图），输出形状为 [1, H, W]。

    参数:
        rgb_image (torch.Tensor): 输入的RGB图像张量，形状为 [3, H, W]。
                                  假设通道顺序为 [R, G, B]。

    返回:
        torch.Tensor: 亮度图，形状为 [1, H, W]。
    """
    assert rgb_image.dim() == 3 and rgb_image.shape[0] == 3, \
        f"输入必须是形状为 [3, H, W] 的张量，但得到 {rgb_image.shape}"

    # 定义亮度权重（符合BT.601标准）
    weights = torch.tensor([0.299, 0.587, 0.114], device=rgb_image.device, dtype=rgb_image.dtype)
    
    # 对通道维度加权求和: [3, H, W] * [3, 1, 1] -> [3, H, W]，然后在通道维度求和
    luminance = torch.sum(rgb_image * weights.view(3, 1, 1), dim=0, keepdim=True)
    
    return luminance