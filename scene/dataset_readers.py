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
import imageio
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
from plyfile import PlyData, PlyElement
from scene.gaussian_model import BasicPointCloud
import copy
from utils.video_utils import get_spiral_render_path


class CameraInfo(NamedTuple):
    uid: int                # 相机id
    R: np.array             # 旋转矩阵
    T: np.array             # 平移向量
    FovY: np.array          # 垂直视场角
    FovX: np.array          # 水平视场角
    image: np.array         # 图像对象
    image_path: str         # 图像路径
    image_name: str         # 图像文件名
    width: int              # 图像宽度
    height: int             # 图像高度


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud    # 点云对象
    train_cameras: list             # 训练相机列表
    test_cameras: list              # 测试相机列表
    nerf_normalization: dict        # 归一化 nerf 信息字典
    ply_path: str                   # 点云文件路径


def getNerfppNorm(cam_info):

    # 计算相机中心点和对角线长度
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)                            # 将cam_centers数组展平为一维数组
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)    # 计算cam_centers数组的平均中心点坐标
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)  # 计算每个点距离中心点的距离
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    # 将相机中心在世界坐标系中的位置添加到cam_centers列表中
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
    keys = list(cam_extrinsics.keys())
    assert len(keys) % 5 == 0
    
    for i in range(len(keys)):
        key = keys[i]
        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]  # camera_id 在后续没有再用到
        exr_name = os.path.basename(extr.name).split("_")[0] + ".exr"

        height = intr.height
        width = intr.width
        uid = intr.id
        
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        exr_folder = os.path.join(basedir, "exr")
        image_hdr_path = os.path.join(exr_folder, os.path.basename(exr_name))
        image_hdr_name = os.path.basename(image_hdr_path).split(".")[0]

        image_hdr_np = np.array(imageio.imread(image_hdr_path)).astype(np.float32)
        # if image_hdr_np.shape[2] == 4:
        #     image_hdr_np = image_hdr_np[:, :, :3]
        # image_hdr_np /= np.max(image_hdr_np)
        # image_hdr_np = tonemap(image_hdr_np)
        # image_hdr = Image.fromarray((image_hdr_np * 255).astype(np.uint8))

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image_hdr_np, image_path=image_hdr_path,
                                image_name=image_hdr_name, width=width, height=height)
        cam_infos.append(cam_info)
        
        i += 5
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


def readColmapSceneInfo(path, eval):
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

    # colmap 根据 测试的list来每8个抽一个
    if eval:
        i_train = []
        i_test = []
        exp_num = 5
        # [0, 2, 4, 10, 12, 14, 20, 22, 24, 30, 32, 34, 40, 42, 44, 50, 52, 54, 60, 62, 64, 70, 72, 74, 80, 82, 84, 90, 92, 94, 100, 102, 104, 110, 112, 114, 120, 122, 124, 130, 132, 134, 140, 142, 144, 150, 152, 154, 160, 162, 164, 170, 172, 174]
        for i in range(len(cam_infos) // (exp_num*2) + 1):         # 为什么是间隔为 2 的取呢？ 训练集和测试集
            step = i*exp_num*2
            i_train.append(step+0)
            i_train.append(step+2)
            i_train.append(step+4)
        
        #[5, 6, 7, 8, 9, 15, 16, 17, 18, 19, 25, 26, 27, 28, 29, 35, 36, 37, 38, 39, 45, 46, 47, 48, 49, 55, 56, 57, 58, 59, 65, 66, 67, 68, 69, 75, 76, 77, 78, 79, 85, 86, 87, 88, 89, 95, 96, 97, 98, 99, 105, 106, 107, 108, 109, 115, 116, 117, 118, 119, 125, 126, 127, 128, 129, 135, 136, 137, 138, 139, 145, 146, 147, 148, 149, 155, 156, 157, 158, 159, 165, 166, 167, 168, 169]
        for i in range(len(cam_infos) // (exp_num*2)):
            step = (2*i+1)*exp_num
            i_test.append(step+0)
            i_test.append(step+1)
            i_test.append(step+2)
            i_test.append(step+3)
            i_test.append(step+4)

        i_train = np.sort(np.array(i_train).reshape([-1]))
        i_test = np.sort(np.array(i_test).reshape([-1]))

        print("Traininig set:", i_train)
        print("Testing set:", i_test)

        train_cam_infos = [cam_infos[i] for i in i_train]
        test_cam_infos = [cam_infos[i] for i in i_test]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, f"sparse/0/points3D.ply")
    # ply_path = os.path.join(path, 'points3d_colmap_all.ply')
    bin_path = os.path.join(path, f"sparse/0/points3D.bin")
    txt_path = os.path.join(path, f"sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


# ----------------------------------------- hdr 数据处理篇 -----------------------------------------
def TransformPosesToCamera(render_poses,sample_cam,args):
    # random focal
    cam_infos = []
    sample_cam_temp = copy.deepcopy(sample_cam)

    for idx in range(render_poses.shape[0]):
        R = np.array(render_poses[idx][:3, :3], np.float32)#.transpose(1, 0)
        T = np.array(render_poses[idx][:3, 3], np.float32)
        cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=sample_cam_temp.FovY, FovX=sample_cam_temp.FovX, image=sample_cam_temp.image, image_path=sample_cam_temp.image_path,
                                image_name=sample_cam_temp.image_name, width=sample_cam_temp.width, height=sample_cam_temp.height))
    
    return cam_infos


def GenSpiralCameras(train_cameras, args):
    all_c2ws = []
    for cam in train_cameras:
        exts = np.concatenate((cam.R.transpose(1, 0),np.expand_dims(cam.T, axis=1)),axis = 1)
        temp = np.expand_dims(np.array((0,0,0,1)),axis=0)
        exts_homo = np.concatenate((exts,temp),axis = 0)
        focal = fov2focal(cam.FovX,cam.width)
        all_c2ws.append(np.linalg.inv(exts_homo))
    all_c2ws = np.stack(all_c2ws)
    render_poses = get_spiral_render_path(all_c2ws,focal=focal)
    render_camera_info = TransformPosesToCamera(render_poses,train_cameras[0],args)
    return render_camera_info


sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
}