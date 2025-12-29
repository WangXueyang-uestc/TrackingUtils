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
import struct
TAG_FLOAT = 202021.25
TAG_CHAR = "PIEH"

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

def cam_read_sintel(filename):
    """Read camera data, return (M,N) tuple.

    M is the intrinsic matrix, N is the extrinsic matrix, so that

    x = M*N*X,
    with x being a point in homogeneous image pixel coordinates, X being a
    point in homogeneous world coordinates.
    """
    f = open(filename, "rb")
    check = np.fromfile(f, dtype=np.float32, count=1)[0]
    assert (
        check == TAG_FLOAT
    ), " cam_read:: Wrong tag in flow file (should be: {0}, is: {1}). Big-endian machine? ".format(
        TAG_FLOAT, check
    )
    M = np.fromfile(f, dtype="float64", count=9).reshape((3, 3))
    N = np.fromfile(f, dtype="float64", count=12).reshape((3, 4))
    return M, N

def read_sintel_dpt(path):
    """
    读取 Sintel 格式的 .dpt 深度文件，返回 shape 为 (H, W) 的 numpy.float32 数组。
    """
    with open(path, 'rb') as f:
        # 前 3 个 int32，通常分别是 magic / width / height
        magic = struct.unpack('i', f.read(4))[0]
        width = struct.unpack('i', f.read(4))[0]
        height = struct.unpack('i', f.read(4))[0]
        # 读取剩余的深度数据：float32 数组
        data = np.fromfile(f, dtype=np.float32, count=width * height)
        depth = data.reshape((height, width))
    return depth

class Sintel(BaseSfMViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.dataset_label = 'Sintel'
        self.scene_list = os.listdir(os.path.join(self.ROOT, "final"))

    def __len__(self):
        return len(self.scene_list)

    def _get_views(self, idx, resolution, rng): 

        scene = self.scene_list[idx]
        imgs_dir = osp.join(self.ROOT, "final", scene)
        imgs_pool = sorted(glob.glob(osp.join(imgs_dir, '*.png')))
        pose_dir = osp.join(self.ROOT, "camdata_left", scene)
        depth_dir = osp.join(self.ROOT, "depth", scene)

        T = len(imgs_pool)
        # randomly choose a scene
        sclae_num = int(np.random.uniform(1, 2))                                             
        start = np.random.choice(np.arange(0, max(T - sclae_num*self.num_views, 1))) 
        idxs = np.arange(start, start+sclae_num*self.num_views, sclae_num).clip(0, T-1)
        images_pick = np.array(imgs_pool)[idxs]

        # get the all attributes
        rgbs = []
        depths = []
        poses = []
        intrs = []
        for i, img_dir_i in enumerate(images_pick):

            img_dir = img_dir_i
            depth_dir = img_dir.replace("final", "depth").replace("png", "dpt")
            extr_intr_dir = img_dir.replace("final", "camdata_left").replace("png", "cam")
            # load rgb and depth
            rgb = imread_cv2(img_dir)
            depth = read_sintel_dpt(depth_dir)
            intr, extr = cam_read_sintel(extr_intr_dir)
            rgbs.append(rgb)
            depths.append(depth)
            poses.append(extr)
            intrs.append(intr)

        rgbs = np.stack(rgbs, axis=0)
        depths = np.stack(depths, axis=0)
        intrs = np.stack(intrs, axis=0)
        poses = np.stack(poses, axis=0)


        # augumentation
        intrinsics = intrs
        poses_ = np.eye(4)[None,...].repeat(len(poses), axis=0)
        poses_[:,:3,:3] = poses[:,:3,:3]
        poses_[:,:3,3] = poses[:,:3,3]

        # crop and resize 
        rgbs, depths, Intrs = resize_crop_video(rgbs, depths, intrinsics, resolution[0])
        # encode the camera poses
        Extrs = torch.from_numpy(poses_)
        camera_poses = torch.inverse(Extrs)  #NOTE: C2W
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
    from models.SpaTrackV2.datasets.base_sfm_dataset import view_name
    from functools import partial
    DATA_DIR = "/mnt/bn/xyxdata/data/4d_data/sintel/training"
    dataset = Sintel(split='train', ROOT=DATA_DIR, 
                     resolution=518, aug_crop=16, num_views=48)
    
    rng = np.random.default_rng(seed=0)
    data_ret = dataset._get_views(5,(518,518),rng)
    from models.SpaTrackV2.datasets.vis3d_check import vis4d
    vis4d(data_ret["rgbs"], data_ret["depths"],
           data_ret["traj_mat"], data_ret["intrs"], track3d=data_ret["traj_3d"],
           workspace="/mnt/bn/xyxdata/home/codes/my_projs/SpaTrack2/viser_result/test")
    import pdb; pdb.set_trace()