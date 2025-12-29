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


import cv2
import numpy as np
def convert_pytorch3d_to_opencv(T_pytorch3d, R_input=None, t_input=None):
    """
    Convert camera extrinsics from PyTorch3D convention to OpenCV convention.
    [1] PyTorch3D: +X left, +Y up, +Z out of screen (right-hand system).
    [2] OpenCV: +X right, +Y down, +Z into screen (right-hand system).
    
    Args:
        T_pytorch3d (torch.Tensor): Camera extrinsics matrix from PyTorch3D.
            Shape: (4, 4) for single camera or (B, 4, 4) for batch of cameras.
        
    Returns:
        R_opencv (np.ndarray): Rotation matrix in OpenCV convention.
            Shape: (3, 3) for single camera or (B, 3, 3) for batch.
        t_opencv (np.ndarray): Translation vector in OpenCV convention.
            Shape: (3,) for single camera or (B, 3) for batch.
    """
    # Check if input is batched
    is_batched = T_pytorch3d.ndim == 3
    batch_size = T_pytorch3d.shape[0] if is_batched else 1
    
    # Extract rotation and translation
    if is_batched:
        R_pytorch3d = T_pytorch3d[:, :3, :3] # (B, 3, 3)
        t_pytorch3d = T_pytorch3d[:, :3, 3]   # (B, 3)
    else:
        R_pytorch3d = T_pytorch3d[:3, :3]    # (3, 3)
        t_pytorch3d = T_pytorch3d[:3, 3]     # (3,)
    
    # Coordinate system transformation matrix
    flip_xy = np.diag([-1, -1, 1])  # Flip X and Y axes
    
    # Apply transformation to rotation and translation
    if is_batched:
        R_opencv = np.zeros((batch_size, 3, 3))
        t_opencv = np.zeros((batch_size, 3))
        for i in range(batch_size):
            R_opencv[i] = R_pytorch3d[i].transpose(1, 0)
            R_opencv[i][:2,:] *= -1
            t_opencv[i] = t_pytorch3d[i]
    else:
        R_opencv = R_pytorch3d.transpose(1, 0)
        t_opencv = t_pytorch3d
    
    return R_opencv, t_opencv

def pose_vectors_to_matrix(rotation_vector, translation_vector):
    """
    Convert rotation vector (Rodrigues) and translation vector to 4x4 transformation matrix
    
    Args:
        rotation_vector (np.ndarray): Rotation vector, shape (3,)
        translation_vector (np.ndarray): Translation vector, shape (3,)
    
    Returns:
        transformation_matrix (np.ndarray): 4x4 transformation matrix, shape (4, 4)
    """
    # Convert rotation vector to rotation matrix (3x3)
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    
    # Build 4x4 transformation matrix
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = rotation_matrix  # Top-left 3x3 is rotation matrix
    transformation_matrix[:3, 3] = translation_vector  # Last column first 3 rows is translation vector
    
    return transformation_matrix

# Batch conversion function (process B poses)
def batch_pose_vectors_to_matrix(rotation_vectors, translation_vectors):
    """
    Batch convert rotation vectors and translation vectors to 4x4 transformation matrices
    
    Args:
        rotation_vectors (np.ndarray): Rotation vectors, shape (B, 3)
        translation_vectors (np.ndarray): Translation vectors, shape (B, 3)
    
    Returns:
        transformation_matrices (np.ndarray): 4x4 transformation matrices, shape (B, 4, 4)
    """
    B = rotation_vectors.shape[0]
    transformation_matrices = np.zeros((B, 4, 4))
    
    for i in range(B):
        transformation_matrices[i] = pose_vectors_to_matrix(
            rotation_vectors[i], translation_vectors[i]
        )
    
    return transformation_matrices

def batch_solve_pnp_fast(points_3d, points_2d, camera_matrix, dist_coeffs=None, 
                         use_extrinsic_guess=False, flags=cv2.SOLVEPNP_ITERATIVE):
    """
    Batch solve PnP problem, supporting parallel processing of B scenes
    
    Args:
        points_3d (np.ndarray): 3D points in world coordinates, shape (B, N, 3)
        points_2d (np.ndarray): 2D points in image plane, shape (B, N, 2)
        camera_matrix (np.ndarray): Camera intrinsic matrix, shape (3, 3) or (B, 3, 3)
        dist_coeffs (np.ndarray, optional): Distortion coefficients, shape (5,) or (B, 5)
        use_extrinsic_guess (bool): Whether to use initial extrinsic guess
        flags (int): PnP solving method, default cv2.SOLVEPNP_ITERATIVE
    
    Returns:
        points_2d_projected (np.ndarray): Projected 2D points, shape (B, N, 2)
        rotation_vectors (np.ndarray): Rotation vectors, shape (B, 3)
        translation_vectors (np.ndarray): Translation vectors, shape (B, 3)
        success_mask (np.ndarray): Success mask, shape (B,)
    """
    # Check input shapes
    B, N = points_3d.shape[:2]
    assert points_2d.shape == (B, N, 2), f"points_2d shape should be (B, N, 2), got {points_2d.shape}"
    
    # Initialize outputs
    points_2d_projected = np.zeros((B, N, 2), dtype=np.float64)
    rotation_vectors = np.zeros((B, 3), dtype=np.float64)
    translation_vectors = np.zeros((B, 3), dtype=np.float64)
    success_mask = np.zeros(B, dtype=bool)
    
    # Handle camera parameters (support single matrix or batch matrices)
    if camera_matrix.ndim == 2:
        camera_matrix_batch = [camera_matrix] * B
    else:
        assert camera_matrix.shape == (B, 3, 3), f"camera_matrix shape should be (3, 3) or (B, 3, 3)"
        camera_matrix_batch = [camera_matrix[i] for i in range(B)]
    
    # Handle distortion coefficients (support single coefficients or batch coefficients)
    if dist_coeffs is None:
        dist_coeffs_batch = [None] * B
    elif dist_coeffs.ndim == 1:
        dist_coeffs_batch = [dist_coeffs] * B
    else:
        assert dist_coeffs.shape == (B, 5), f"dist_coeffs shape should be (5,) or (B, 5)"
        dist_coeffs_batch = [dist_coeffs[i] for i in range(B)]
    
    # Batch solve PnP
    for i in range(B):
        try:
            # Ensure correct input point shapes
            pts_3d = points_3d[i].reshape(-1, 3).astype(np.float64)
            pts_2d = points_2d[i].reshape(-1, 2).astype(np.float64)
            
            # Solve PnP
            success, rvec, tvec = cv2.solvePnP(
                pts_3d, pts_2d, camera_matrix_batch[i], dist_coeffs_batch[i],
                useExtrinsicGuess=use_extrinsic_guess, flags=flags
            )
            
            if success:
                success_mask[i] = True
                rotation_vectors[i] = rvec.flatten()
                translation_vectors[i] = tvec.flatten()
                
                # Project 3D points to 2D image plane
                pts_2d_proj, _ = cv2.projectPoints(
                    pts_3d, rvec, tvec, camera_matrix_batch[i], dist_coeffs_batch[i]
                )
                points_2d_projected[i] = pts_2d_proj.reshape(-1, 2)
            else:
                print(f"Warning: PnP solving failed for scene {i}")
                
        except Exception as e:
            print(f"Error: Exception occurred while processing scene {i}: {e}")
    
    return points_2d_projected, rotation_vectors, translation_vectors, success_mask

class Replica(BaseSfMViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        scene_list = os.listdir(self.ROOT)
        self.scene_list = sorted([osp.join(self.ROOT, scene) for scene in scene_list])

    def __len__(self):
        return len(self.scene_list)

    def _get_views(self, idx, resolution, rng): 
        
        # scene root dir 
        scene = self.scene_list[idx]
        # scene = "/mnt/bn/xyxdata/data/4d_data/dynamic_replica/train/3dec1d-3_obj"
        imgs_pool = sorted(glob.glob(os.path.join(scene, "left", "rgb", "*.png")))
        T = len(imgs_pool)
        # randomly choose a scene
        sclae_num = int(np.random.uniform(4, 6))                                             
        start = np.random.choice(np.arange(0, max(T - sclae_num*self.num_views, 1))) 
        idxs = np.arange(start, start+sclae_num*self.num_views, sclae_num).clip(0, T-1)
        images_pick = np.array(imgs_pool)[idxs]
        
        # get the all attributes
        extrs = []
        rgbs = []
        depths = []
        intrs = []
        tracks3d = []
        tracks2d = []
        visbs = []
        dyn_mask = []

        for i, img_dir_i in enumerate(images_pick):

            img_dir = img_dir_i
            depth_dir = img_dir.replace("rgb/", "depth/").replace(".png", ".npy")
            cam_dir = img_dir.replace("rgb/", "cam/").replace(".png", ".npz")
            traj_dir = img_dir.replace("rgb/", "cam/").replace(".png", ".pth")
            # load rgb and depth
            rgb = imread_cv2(img_dir)
            depth = npy_loader(depth_dir)
            depth[depth==0] = 0.0
            depth[~np.isfinite(depth)] = 0  # invalid
            rgbs.append(rgb)
            depths.append(depth)
            # load pose
            meta = dict(np.load(cam_dir, allow_pickle=True))
            extr_i = np.eye(4)
            R_colmap = meta['pose'][:3,:3]
            t_colmap = meta['pose'][:3,3]
            extr_i[:3,:3] = R_colmap
            extr_i[:3,3] = t_colmap
            extrs.append(extr_i)
            intrs.append(meta['intrinsics'])
            # load the trajectories
            traj_3d = torch.load(traj_dir, weights_only=True)
            tracks3d.append(traj_3d["traj_3d_world"])
            tracks2d.append(traj_3d["traj_2d"])
            visbs.append(traj_3d["verts_inds_vis"])
            dyn_mask.append(traj_3d["instances"])

        rgbs = np.stack(rgbs, axis=0)
        depths = np.stack(depths, axis=0)
        extrs = np.stack(extrs, axis=0)
        intrs = np.stack(intrs, axis=0).astype(np.float32)
        tracks3d = np.stack(tracks3d, axis=0)
        tracks2d = np.stack(tracks2d, axis=0)
        visbs = np.stack(visbs, axis=0)  
        dyn_mask = np.stack(dyn_mask, axis=0)

        # convert BGR to RGB
        T, H, W, _ = rgbs.shape
        # convert them into numpy array
        vis = visbs

        mask_track = vis.sum(axis=0) > T // 3
        tracks3d = tracks3d[:,mask_track,:]
        tracks2d = tracks2d[:,mask_track,:]
        dyn_mask = dyn_mask[:,mask_track]
        vis = vis[:,mask_track]
        # randomly pick self.track_num // 2 points
        if tracks3d.shape[1] > self.track_num // 2:
            # idxs_p = rng.choice(tracks3d.shape[1], self.track_num // 2, replace=True)
            # traj_3d = tracks3d[:,idxs_p,:]
            # traj_2d = tracks2d[:,idxs_p,:]
            # vis = vis[:,idxs_p]
            traj_3d = tracks3d
            traj_2d = tracks2d
            vis = vis
        else:
            traj_2d = np.zeros((self.num_views, self.track_num // 2, 2))
            traj_3d = np.zeros((self.num_views, self.track_num // 2, 3))
            vis = np.zeros((self.num_views, self.track_num // 2))

        if traj_3d.shape[-1] != 3:
            print("The shape of traj_3d is not correct")
            traj_2d = np.zeros((self.num_views, self.track_num // 2, 2))
            traj_3d = np.zeros((self.num_views, self.track_num // 2, 3))
            vis = np.zeros((self.num_views, self.track_num // 2))

        poses = extrs.copy()

        # get tensor track
        # projected_points, rvecs, tvecs, success = batch_solve_pnp_fast(
        #                                 traj_3d, traj_2d[...,:2], intrs
        #                             )
        # poses_ = batch_pose_vectors_to_matrix(rvecs, tvecs)
        R_opencv, t_opencv = convert_pytorch3d_to_opencv(np.linalg.inv(poses))
        poses[:, :3, :3] = R_opencv
        poses[:, :3, 3] = t_opencv
       
        traj_2d = torch.from_numpy(traj_2d)
        traj_3d = torch.from_numpy(traj_3d)
        vis = torch.from_numpy(vis)

        # crop and resize 
        rgbs, depths, Intrs = resize_crop_video(rgbs, depths, intrs, resolution[0])

        # update the visibility
        if traj_3d.sum() != 0:
            traj_3d_one = torch.cat([traj_3d, torch.ones(traj_3d.shape[0], traj_3d.shape[1],1)], dim=-1)
            traj_3d_cam = torch.einsum('tbc,tnc->tnb',
                                        torch.from_numpy(poses).float(), traj_3d_one)
            traj_3d_cam = traj_3d_cam[:, :, :3]
            traj_2d_proj = torch.einsum('tbc,tnc->tnb',
                                        Intrs, traj_3d_cam/ (traj_3d_cam[:,:,2:3].abs()))
            H_, W_ = rgbs.shape[-2:]
            in_scope = (traj_2d_proj[..., 0] > 0) & (traj_2d_proj[..., 0] < W_) & (traj_2d_proj[..., 1] > 0) & (traj_2d_proj[..., 1] < H_)
            vis = vis & in_scope
            traj_3d[...,:2] = traj_2d_proj[...,:2]
            traj_3d[..., 2] = traj_3d_cam[...,2]
            # filter the invisible points
            mask_vis = vis.sum(dim=0) > 0
            traj_3d = traj_3d[:, mask_vis]
            vis = vis[:, mask_vis]
            # pick fixed number of points
            if traj_3d.shape[1] < self.track_num // 2:
                traj_3d = torch.zeros(self.num_views, self.track_num // 2, 3)
                vis = torch.zeros(self.num_views, self.track_num // 2)
            else:
                idxs_p = rng.choice(traj_3d.shape[1], self.track_num // 2, replace=False)
                traj_3d = traj_3d[:, idxs_p]
                vis = vis[:, idxs_p]
            
        # encode the camera poses
        Extrs = torch.from_numpy(poses)
        camera_poses = torch.inverse(Extrs)  #NOTE: C2W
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
        traj_3d[..., 2] = traj_3d[..., 2] / Radius
        depth_cano[depth_cano==torch.nan] = 0
        syn_real = torch.tensor([1])
        metric_rel = torch.tensor([1])
        static = torch.tensor([0])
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
    from models.videocam.datasets.base_sfm_dataset import view_name
    from functools import partial
    import shutil
    DATA_DIR = "/mnt/bn/xyxdata/data/4d_data/dynamic_replica/train"
        
    dataset = Replica(split='train', ROOT=DATA_DIR, 
                     resolution=336, aug_crop=16, num_views=16)
    
    rng = np.random.default_rng(seed=0)
    data_ret = dataset._get_views(100,(336,336),rng)
    
    # check the 2d tracking vis
    # viser = Visualizer(save_dir=".", grayscale=False, 
    #                  fps=10, pad_value=0, tracks_leave_trace=5)

    # viser.visualize(video=data_ret["rgbs"][None],
    #                  tracks=data_ret["traj_3d"][None,..., :2],
    #                  visibility=data_ret["vis"][None], filename="test")
    
    # check the 4d visualization
    from models.SpaTrackV2.datasets.vis3d_check import vis4d
    vis4d(data_ret["rgbs"], data_ret["depths"],
           data_ret["traj_mat"], data_ret["intrs"], track3d=data_ret["traj_3d"],
           workspace="/mnt/bn/xyxdata/home/codes/my_projs/SpaTrack2/viser_result/test")
    import pdb; pdb.set_trace()