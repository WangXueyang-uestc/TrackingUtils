import os.path as osp
import os
import sys
import json
import itertools
import time
from collections import deque
import torch
import tqdm
import concurrent.futures
import psutil
import io
import cv2
from PIL import Image
import numpy as np
from models.SpaTrackV2.models.utils import matrix_to_quaternion

from models.SpaTrackV2.datasets.base_sfm_dataset import BaseSfMViewDataset
from models.SpaTrackV2.models.utils import (
    camera_to_pose_encoding, pose_encoding_to_camera
)
from models.SpaTrackV2.models.camera_transform import normalize_cameras
from models.SpaTrackV2.datasets.tartan_utils.traj_tf import ned2cam
from models.SpaTrackV2.datasets.tartan_utils.cam_tf import pos_quats2SE_matrices
from models.SpaTrackV2.datasets.dataset_util import (
    imread_cv2, npz_loader, read_video,npy_loader,resize_crop_video,logsig_fn, inv_logsig_fn
)
import glob
from models.SpaTrackV2.datasets.dataset_util import (
    imread_cv2, npz_loader, read_video,npy_loader,resize_crop_video
)

def read_nptxt(file_path):
    with open(file_path, 'r') as file:
        data = []
        for line in file:
            try:
                row = [float(x) for x in line.split()]
                data.append(row)
            except Exception as e:
                continue

    data = np.array(data)
    return data

class Tartan(BaseSfMViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.dataset_label = 'Tartan'
        meta_json = osp.join(self.ROOT, 'tartan_meta.json')
        with open(meta_json, 'r') as f:
            self.scene_list = json.load(f)
        self.exception_scene = ["/mnt/bn/liheyang/DepthDatasets/TartanAir/seasidetown/Easy/seasidetown/seasidetown/Easy/P002"]
        self.scene_list = [scene for scene in self.scene_list if scene not in self.exception_scene]
        self.intr = np.array([[320.0, 0, 320.0], [0, 320.0, 240.0], [0, 0, 1]])

    def __len__(self):
        return len(self.scene_list)

    def _get_views(self, idx, resolution, rng): 

        scene = self.scene_list[idx]
        imgs_pool = sorted(glob.glob(osp.join(scene, "image_left", '*.png')))
        pose_dir = osp.join(scene, "pose_left.txt")
        poses = read_nptxt(pose_dir)

        T = len(imgs_pool)
        # randomly choose a scene
        sclae_num = int(np.random.uniform(1, 1))                                             
        start = np.random.choice(np.arange(0, max(T - sclae_num*self.num_views, 1))) 
        idxs = np.arange(start, start+sclae_num*self.num_views, sclae_num).clip(0, T-1)
        images_pick = np.array(imgs_pool)[idxs]
        poses_pick = poses[idxs]

        # get the all attributes
        rgbs = []
        depths = []
        for i, img_dir_i in enumerate(images_pick):

            img_dir = img_dir_i
            depth_dir = img_dir.replace("image_left", "depth_left").replace("png", "npy").replace("_left.npy", "_left_depth.npy")
            # load rgb and depth
            rgb = imread_cv2(img_dir)
            depth = npy_loader(depth_dir)
            rgbs.append(rgb)
            depths.append(depth)

        rgbs = np.stack(rgbs, axis=0)
        depths = np.stack(depths, axis=0)

        poses = ned2cam(poses_pick)

        # augumentation
        intrinsics = self.intr[None,...].repeat(len(rgbs), axis=0)

        # crop and resize 
        rgbs, depths, Intrs = resize_crop_video(rgbs, depths, intrinsics, resolution[0])
        # encode the camera poses
        SEs = np.array(pos_quats2SE_matrices(poses))
        Extrs = torch.from_numpy(SEs)
        camera_poses = Extrs  #NOTE: C2W
        focal0 = Intrs[:, 0, 0] / resolution[0]
        focal1 = Intrs[:, 1, 1] / resolution[0]
        focal = (focal0.unsqueeze(1)+focal1.unsqueeze(1))/2
        
        # compute the radius for the whole scene  
        camera_poses = torch.inverse(camera_poses[:1]) @ camera_poses
        T_center = camera_poses[:, :3, 3].mean(dim=0)
        Radius = (camera_poses[:, :3, 3].norm(dim=1).max())
        # if Radius < 1e-2:
        Radius = 1
        camera_poses[:, :3, 3] = (camera_poses[:, :3, 3])/Radius
        R = camera_poses[:, :3, :3]
        t = camera_poses[:, :3, 3]
        rot_vec = matrix_to_quaternion(R)
        pose_enc = torch.cat([t, rot_vec, focal], dim=1)
        # depth_cano = Radius*focal[:,:,None,None] / depths.clamp(min=1e-3)
        depth_cano = depths / Radius
        
        traj_3d = torch.zeros(self.num_views, self.track_num, 3)
        vis = torch.zeros(self.num_views, self.track_num)
        
        syn_real = torch.tensor([1])
        metric_rel = torch.tensor([1])
        data_dir = scene
        views = dict(
            rgbs=rgbs,
            depths=depth_cano,
            pose_enc=pose_enc,
            traj_mat=camera_poses,
            intrs=Intrs,
            traj_3d=traj_3d,
            vis=vis,
            syn_real=syn_real,
            metric_rel=metric_rel,
            data_dir=data_dir
        )

        return views


if __name__ == "__main__":
    from models.videocam.datasets.base_sfm_dataset import view_name
    from functools import partial
    DATA_DIR = "/mnt/bn/liheyang/DepthDatasets/TartanAir"
    dataset = Tartan(split='train', ROOT=DATA_DIR, 
                     resolution=518, aug_crop=16, num_views=48)
    
    rng = np.random.default_rng(seed=0)
    data_ret = dataset._get_views(0,(518,518),rng)
    from models.videocam.datasets.vis3d_check import vis4d
    vis4d(data_ret["rgbs"], data_ret["depths"],
           data_ret["traj_mat"], data_ret["intrs"], track3d=data_ret["traj_3d"],
           workspace="/mnt/bn/xyxdata/home/codes/my_projs/SpaTrack2/viser_result/test")
    import pdb; pdb.set_trace()