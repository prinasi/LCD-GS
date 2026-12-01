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
import pyexr
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov
import numpy as np
import torch
from plyfile import PlyData, PlyElement
from scene.gaussian_model import BasicPointCloud


class CameraInfo(NamedTuple):
    uid: int               
    R: np.array             
    T: np.array             
    FovY: np.array          
    FovX: np.array          
    image: np.array         
    image_path: str        
    image_name: str         
    width: int              
    height: int
       

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud 
    train_cameras: list             
    test_cameras: list             
    nerf_normalization: dict        
    ply_path: str     
    max_radiance: float = 1.0                


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)  
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1
    translate = -center

    return {"translate": translate, "radius": radius}


def check_image_matches_camera(image, intr):
    """The image must be the camera's frame, optionally area-downsampled by an integer factor
    (dng_to_exr.py --factor crops to a multiple of the factor, hence floor). Anything else, e.g. the
    4032x3024 distorted capture paired with a 4010x3007 undistorted PINHOLE model, would silently use
    the wrong field of view and geometry."""
    rows, cols = image.shape[:2]
    factor = max(1, round(intr.width / cols))
    if (cols not in (intr.width // factor, -(-intr.width // factor))
            or rows not in (intr.height // factor, -(-intr.height // factor))):
        raise ValueError(
            f"Image size {cols}x{rows} does not match COLMAP camera {intr.id} ({intr.model} "
            f"{intr.width}x{intr.height}) or an integer downsampling of it. The images and sparse/0 "
            f"must come from the same (distorted or undistorted) geometry.")


def centered_pinhole(image, intr):
    """Resample an image to a pinhole camera whose principal point is the image center.

    The renderer only knows a field of view, so an off-center principal point or radial distortion
    would misplace every pixel. The crop is the largest one centered on the principal point that stays
    inside the source. Returns (image, width, height) with the size in the units of the camera model.
    """
    check_image_matches_camera(image, intr)
    if intr.model == "PINHOLE":
        fx, fy, cx, cy = intr.params
        k = 0.0
    else:
        fx, cx, cy = intr.params[:3]
        fy = fx
        k = intr.params[3] if intr.model == "SIMPLE_RADIAL" else 0.0
    if k == 0 and abs(cx - intr.width / 2) < 0.01 and abs(cy - intr.height / 2) < 0.01:
        return image, intr.width, intr.height
    rows, cols = image.shape[:2]
    sx, sy = intr.width / cols, intr.height / rows
    half_w, half_h = min(cx, intr.width - cx), min(cy, intr.height - cy)
    shrink = 1.0 / (1.0 + max(k, 0.0) * ((half_w / fx) ** 2 + (half_h / fy) ** 2))
    # Multiples of four keep the later halving exact.
    out_w, out_h = int(2 * half_w * shrink / sx) // 4 * 4, int(2 * half_h * shrink / sy) // 4 * 4
    x = (np.arange(out_w) + 0.5 - out_w / 2) * sx / fx
    y = (np.arange(out_h) + 0.5 - out_h / 2) * sy / fy
    x, y = np.meshgrid(x, y)
    radial = 1.0 + k * (x ** 2 + y ** 2)
    grid = np.stack([2 * (fx * x * radial + cx) / intr.width - 1,
                     2 * (fy * y * radial + cy) / intr.height - 1], axis=-1).astype(np.float32)
    source = torch.from_numpy(image).permute(2, 0, 1)[None]
    resampled = torch.nn.functional.grid_sample(source, torch.from_numpy(grid)[None], mode="bilinear",
                                                padding_mode="border", align_corners=False)
    return resampled[0].permute(1, 2, 0).numpy(), out_w * sx, out_h * sy


def radiance_folder(basedir, images="exr"):
    """Folder of HDR images. There is no fallback, so a model is never scored against different ground truth."""
    folder = os.path.join(basedir, images)
    if not os.path.isdir(folder):
        hint = ""
        if os.path.isdir(os.path.join(basedir, "exr_linear")):
            hint = " (this scene has exr_linear: pass --images exr_linear)"
        raise FileNotFoundError(f"HDR images not found: {folder}{hint}")
    return folder


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_point_colors(pcd, train_cam_infos):
    """SfM colors come from a gamma-encoded, differently exposed JPEG. Invert sRGB and match the images' median."""
    colors = srgb_to_linear(pcd.colors)
    weights = np.array([0.2126, 0.7152, 0.0722])
    target = np.median(np.concatenate([(cam.image[::16, ::16, :3] @ weights).ravel() for cam in train_cam_infos]))
    gain = target / max(np.median(colors @ weights), 1e-6)
    return pcd._replace(colors=np.maximum(colors * gain, 1e-5))


def readColmapCameras(cam_extrinsics, cam_intrinsics: dict, basedir, images="exr"):
    cam_infos = []
    exr_folder = radiance_folder(basedir, images)
    
    for key in cam_extrinsics:
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        exr_name = os.path.splitext(extr.name)[0].split("_")[0] + ".exr"

        uid = extr.id  # per image; intr.id is the shared camera id (1 for every image here)

        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        image_hdr_path = os.path.join(exr_folder, exr_name)
        image_hdr_name = os.path.basename(image_hdr_path).split(".")[0]
        # Raw captures have slightly negative values below the black level. The tonemap needs x >= 0.
        image_hdr = np.maximum(pyexr.read(image_hdr_path).astype(np.float32), 0)

        if intr.model == "SIMPLE_PINHOLE" or intr.model == "SIMPLE_RADIAL":
            focal_length_x = focal_length_y = intr.params[0]
        elif intr.model == "PINHOLE":
            focal_length_x, focal_length_y = intr.params[:2]
        else:
            assert False, "Colmap camera model not handled: use PINHOLE, SIMPLE_PINHOLE or SIMPLE_RADIAL"
        image_hdr, width, height = centered_pinhole(image_hdr, intr)
        FovY = focal2fov(focal_length_y, height)
        FovX = focal2fov(focal_length_x, width)

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image_hdr, image_path=image_hdr_path,
                                image_name=image_hdr_name, width=width, height=height)
        cam_infos.append(cam_info)
        
    return cam_infos


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def readColmapSceneInfo(path, eval, llffhold: int = 5, val_hold: int = 0, images: str = "exr", linear_init: bool = False):
    try:
        cameras_extrinsic_file = os.path.join(path, f"sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, f"sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, f"sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, f"sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, basedir=path, images=images)
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    if eval:
        i_train = []
        i_test = []
        
        for i in range(len(cam_infos)):
            if (i + 1) % llffhold == 0:
                i_test.append(i)
            else:
                i_train.append(i)

        if val_hold:
            # Tuning split: the test views are neither trained on nor reported.
            i_test = i_train[val_hold - 1::val_hold]
            i_train = [i for i in i_train if i not in i_test]

        i_train = np.sort(np.array(i_train).reshape([-1]))
        i_test = np.sort(np.array(i_test).reshape([-1]))

        print("Traininig set:", i_train)
        print("Testing set:", i_test)

        train_cam_infos = [cam_infos[i] for i in i_train]
        test_cam_infos = [cam_infos[i] for i in i_test]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    # r99 = max([np.percentile(cam.image, 99) for cam in train_cam_infos])
    # max_radiance = max([np.max(cam.image) for cam in train_cam_infos])
    # max_radiance /= max(r99, 1.0)
    max_radiance = 1.0
    
    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, f"sparse/0/points3D.ply")
    bin_path = os.path.join(path, f"sparse/0/points3D.bin")
    txt_path = os.path.join(path, f"sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)

    pcd = fetchPly(ply_path)
    if linear_init:
        pcd = linear_point_colors(pcd, train_cam_infos)
    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           max_radiance=max_radiance,
                           ply_path=ply_path)
    return scene_info
