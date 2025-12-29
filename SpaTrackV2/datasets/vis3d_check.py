import os, sys
import cv2
import numpy as np
import os.path as osp
from PIL import Image
import torch

def vis4d(rgbs, depths, extrs, intrs, track3d=None, workspace="./test"):
    """
    This script is used to visualize the rgbs, depths, extrs, intrs in the 3d,
    in order to check whether the data is correct.
    
    Args:
        rgbs: list of np.array, (T, H, W, 3)
        depths: list of np.array, (T, H, W)
        extrs: list of np.array, (T, 4, 4)
        intrs: list of np.array, (3, 3)
    
    """

    os.makedirs(workspace, exist_ok=True)
    color_pts = []
    for i, pack_data in enumerate(zip(rgbs, depths, extrs, intrs)):
        rgb, depth, extr, intr = pack_data
        if track3d is not None:
            track_i = track3d[i] # N 3
            # get the world space points
            track_i_3d = track_i[:, :3].clone()
            track_i_3d[:, 2] = 1
            track_i_3d = torch.einsum('ij,nj->ni', torch.inverse(intr).float(), track_i_3d.float())
            track_i_3d *= track_i[:, 2:3]
            track_i_3d = track_i_3d.repeat(1,2)
            track_i_3d[:,3:] = 255
            color_pts.append(track_i_3d)
        # save the image and depth
        pil_img = Image.fromarray(rgb.permute(1, 2, 0).cpu().numpy())
        pil_img.save(osp.join(workspace, f'frame_{i:04d}.png'))
        np.save(osp.join(workspace, f'frame_{i:04d}.npy'), depth[0].cpu().numpy())
    if track3d is not None:
        color_pts = torch.stack(color_pts, dim=0)
        np.save(osp.join(workspace, 'colored_track3d.npy'), color_pts.cpu().numpy())
    np.save(osp.join(workspace, 'extrinsics.npy'), extrs.cpu().numpy())
    np.save(osp.join(workspace, f'intrinsics.npy'), intrs.cpu().numpy())
    mask = (depths[:,0]!=0)
    max_thred = depths[:,0][mask].mean() + 3*depths[:,0][mask].std()
    mask &= depths[:,0] < max_thred
    np.save(osp.join(workspace, f'conf.npy'), mask.float().cpu().numpy())

    # run the visualize code 
    os.system(f"python /mnt/bn/robot-sim-hl/users/longyushi/workdir/UniTrack/SpaTrack2/viser/visualizer_spatracker.py --data={workspace} --vis_type 'RGBD' '3D_Tracks'")