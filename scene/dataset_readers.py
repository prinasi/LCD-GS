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


def readColmapCameras(cam_extrinsics, cam_intrinsics: dict, basedir):
    cam_infos = []
    
    for key in cam_extrinsics:
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        exr_name = os.path.splitext(extr.name)[0].split("_")[0] + ".exr"

        height = intr.height
        width = intr.width
        uid = intr.id
        
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model == "SIMPLE_PINHOLE" or intr.model == "SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        exr_folder = os.path.join(basedir, "exr")
        image_hdr_path = os.path.join(exr_folder, exr_name)
        image_hdr_name = os.path.basename(image_hdr_path).split(".")[0]
        image_hdr = pyexr.read(image_hdr_path).astype(np.float32)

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


def readColmapSceneInfo(path, eval, llffhold: int = 5):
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

    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, basedir=path)
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    if eval:
        i_train = []
        i_test = []
        
        for i in range(len(cam_infos)):
            if (i + 1) % llffhold == 0:
                i_test.append(i)
            else:
                i_train.append(i)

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
    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           max_radiance=max_radiance,
                           ply_path=ply_path)
    return scene_info
