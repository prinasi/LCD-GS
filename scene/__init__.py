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
import random
import json
from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.system_utils import searchForMaxIteration


class Scene:

    gaussians : GaussianModel

    def __init__(self, args: ModelParams, gaussians: GaussianModel, exp_logger=None, load_path="", load_iteration=None, shuffle=True):
        self.model_path = args.model_path
        # argparse keeps booleans as strings here.
        self.linear_init = str(getattr(args, "linear_init", False)).lower() == "true"
        self.loaded_iter = None
        self.gaussians = gaussians

        print(args.source_path)
        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = readColmapSceneInfo(args.source_path, args.eval, args.llffhold, getattr(args, "val_hold", None) or 0,
                                             getattr(args, "images", None) or "exr", self.linear_init)
        else:
            assert False, "Could not recognize scene type!"

        if load_iteration is not None:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        args.max_radiance = scene_info.max_radiance
        self.cameras_extent = scene_info.nerf_normalization["radius"]

        print("Loading Training Cameras")
        self.train_cameras = cameraList_from_camInfos(scene_info.train_cameras,  args)
        print("Loading Test Cameras")
        self.test_cameras = cameraList_from_camInfos(scene_info.test_cameras, args)

        if load_path != "":
            self.gaussians.load_ply(os.path.join(load_path, "point_cloud.ply"))
            print("Loading trained model at {}".format(load_path))
        elif self.loaded_iter is not None:
            point_cloud_path = os.path.join(self.model_path, "point_cloud", "iteration_{}".format(self.loaded_iter), "point_cloud.ply")
            self.gaussians.load_ply(point_cloud_path)
            print("Loading trained model at iteration {}".format(self.loaded_iter))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, linear_init=self.linear_init)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))


    def getTrainCameras(self,):
        return self.train_cameras

    def getTestCameras(self):
        return self.test_cameras
