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
from models.SpaTrackV2.utils.visualizer import Visualizer

import glob
from models.SpaTrackV2.datasets.dataset_util import (
    imread_cv2, npz_loader, read_video,npy_loader,resize_crop_video
)
from scipy.ndimage import median_filter

class CustomVid(BaseSfMViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        scene_list = os.listdir(self.ROOT)
        self.scene_list = [osp.join(self.ROOT, scene) for scene in scene_list if (os.path.isdir(osp.join(self.ROOT, scene))) and "_KINETICS" not in scene]
        self.DAVIS_list = [osp.join(self.ROOT, scene) for scene in scene_list if (os.path.isdir(osp.join(self.ROOT, scene)) and "_DAVIS" in scene)]
        # self.scene_list = self.scene_list + 80*self.DAVIS_list
        self.KINECTIS_list = [osp.join(self.ROOT, scene) for scene in scene_list if (os.path.isdir(osp.join(self.ROOT, scene)) and "_KINETICS" in scene)]
        self.scene_list = self.scene_list + 80*self.DAVIS_list + 2*self.KINECTIS_list
        # self.scene_list = self.KINECTIS_list + 50*self.DAVIS_list

    def __len__(self):
        return len(self.scene_list)

    def _get_views(self, idx, resolution, rng): 
        
        #TODO: remove this
        scene = self.scene_list[idx]
        imgs_pool = sorted(glob.glob(osp.join(scene, "rgbs", '*.png')))
        if len(imgs_pool) == 0:
            return self._get_views(rng.choice(len(self.scene_list)), resolution, rng)
        T = len(imgs_pool)
        # randomly choose a scene
        if "DAVIS" in scene:
            scale_num = 1
        else:
            scale_num = int(np.random.uniform(2, 4))                                             
        start = np.random.choice(np.arange(0, max(T - scale_num*self.num_views, 1))) 
        idxs = np.arange(start, start+scale_num*self.num_views, scale_num).clip(0, T-1)
        images_pick = np.array(imgs_pool)[idxs]
        # get the all attributes
        rgbs = []
        for i, img_dir_i in enumerate(images_pick):

            img_dir = img_dir_i
            # load rgb and depth
            try:
                rgb = imread_cv2(img_dir)
                rgbs.append(rgb)
            except:
                print(f"Error loading image {img_dir}")
                return self._get_views(rng.choice(len(self.scene_list)), resolution, rng)

        rgbs = torch.from_numpy(np.stack(rgbs, axis=0)).permute(0,3,1,2)
        # load the meta data
        try:
            meta_data = np.load(osp.join(scene, "meta.npy"), allow_pickle=True).item()
        except:
            return self._get_views(rng.choice(len(self.scene_list)), resolution, rng)
        tracks2d = np.stack(meta_data["traj_2d"][0][idxs], axis=0)
        if "valid_mask" in meta_data:
            vis = np.stack(meta_data["valid_mask"][0][idxs], axis=0)
        elif "visbility" in meta_data:
            vis = np.stack(meta_data["visbility"][0][idxs], axis=0)
        
        # except:
        #     print(f"Error loading meta data {scene}")
            # return self._get_views(rng.choice(len(self.scene_list)), resolution, rng)

        # convert BGR to RGB
        T, H, W, _ = rgbs.shape
        # convert them into numpy array
        mask_track = vis.sum(axis=0) > 2
        tracks2d = tracks2d[:,mask_track,:]
        vis = vis[:,mask_track]
        # randomly pick 256 points

        traj_3d = np.zeros((self.num_views, tracks2d.shape[1], 3))
        traj_2d = tracks2d
        vis = vis

        # get tensor track
        traj_2d = torch.from_numpy(traj_2d)
        traj_3d = torch.from_numpy(traj_3d)
        vis = torch.from_numpy(vis)

        if traj_2d.shape[1] > 256:
            idxs_p = rng.choice(traj_2d.shape[1], 256, replace=False)
            traj_2d = traj_2d[:, idxs_p]
            traj_3d = traj_3d[:, idxs_p]
            vis = vis[:, idxs_p]
        
        depths = 0*rgbs[:,:1]
        # encode the camera poses
        poses = np.eye(4)[None].repeat(self.num_views, axis=0)
        Extrs = torch.from_numpy(poses)
        camera_poses = torch.inverse(Extrs)  #NOTE: C2W
        Intrs = torch.from_numpy(np.eye(3)[None].repeat(self.num_views, axis=0))
        focal0 = Intrs[:, 0, 0] / resolution[0]
        focal1 = Intrs[:, 1, 1] / resolution[0]
        focal = (focal0.unsqueeze(1)+focal1.unsqueeze(1))/2
        # first frame normalize  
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
        # depth_cano = Radius*focal[:,:,None,None] / depths.clamp(min=1e-6)
        depth_cano = depths / Radius
        traj_3d[..., :2] = traj_2d 
        depth_cano[depth_cano==torch.nan] = 0
        syn_real = torch.tensor([1])
        metric_rel = torch.tensor([1])
        static = torch.tensor([0])
        if "valid_mask" in meta_data:
            data_dir = "stereo4d"
        else:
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
            static=static,
            data_dir=data_dir
        )
        
        return views


if __name__ == "__main__":
    from functools import partial    
    DATA_DIR = "/mnt/bn/xyxdata/data/4d_data/ytb_data/"
    
    dataset = CustomVid(split='train', ROOT=DATA_DIR, 
                     resolution=518, aug_crop=16, num_views=60)
    
    rng = np.random.default_rng(seed=0)
    data_ret = dataset._get_views(0,(518,518),rng)
    
    # check the 2d tracking vis
    viser = Visualizer(save_dir=".", grayscale=False, 
                     fps=10, pad_value=0, tracks_leave_trace=5)

    viser.visualize(video=data_ret["rgbs"][None],
                     tracks=data_ret["traj_3d"][None,..., :2],
                     visibility=data_ret["vis"][None], filename="test")
    
    # check the 4d visualization
    from models.SpaTrackV2.datasets.vis3d_check import vis4d
    vis4d(data_ret["rgbs"], data_ret["depths"],
           data_ret["traj_mat"], data_ret["intrs"], track3d=data_ret["traj_3d"],
           workspace="/mnt/bn/xyxdata/home/codes/my_projs/SpaTrack2/viser_result/test")
    import pdb; pdb.set_trace()