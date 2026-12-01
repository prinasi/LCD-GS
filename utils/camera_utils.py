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
import torch.nn.functional as F
from scene.cameras import Camera
import numpy as np
from utils.graphics_utils import fov2focal


def loadCam(args, id, cam_info):
    orig_h, orig_w = cam_info.image.shape[:2]

    # Some EXRs (synthetic Blender renders) carry an alpha channel. It is NOT an object mask:
    # alpha < 1 marks transparent/emissive regions (windows, glass) whose RGB is valid HDR
    # radiance, so only RGB is used as ground truth and no alpha mask is applied.
    # (The old `shape[1] == 4` check compared the image height, so the mask was never applied.)
    image_rgb = torch.from_numpy(np.ascontiguousarray(cam_info.image[..., :3])).permute(2, 0, 1)

    if args.resolution != 1.0:
        resolution = round(orig_h/args.resolution), round(orig_w/args.resolution)  # (H, W) for F.interpolate
        resized_image_hdr = F.interpolate(
            image_rgb.unsqueeze(0), size=resolution, mode="bilinear", align_corners=False
        ).squeeze(0)
    else:
        resized_image_hdr = image_rgb

    gt_image_hdr = resized_image_hdr / args.max_radiance
    loaded_mask = None

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  gt_alpha_mask=loaded_mask, image=gt_image_hdr, image_name=cam_info.image_name,
                  uid=id, data_device=args.data_device)


def cameraList_from_camInfos(cam_infos, args):
    camera_list = []
    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c))

    return camera_list


def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry
