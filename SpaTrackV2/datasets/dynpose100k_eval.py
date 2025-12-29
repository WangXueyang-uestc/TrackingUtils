import io
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from einops import rearrange
from PIL import Image

from models.SpaTrackV2.utils.model_utils import sample_features5d, bilinear_sampler
from models.SpaTrackV2.models.tracker3D.spatrack_modules.alignment import align_depth_affine
import pickle
import glob
import decord

def get_jpeg_byte_hw(jpeg_bytes: bytes):
    with io.BytesIO(jpeg_bytes) as img_bytes:
        img = Image.open(img_bytes)
        img = img.convert("RGB")
    return np.array(img).shape[:2]


def get_new_hw_with_given_smallest_side_length(*, orig_height: int, orig_width: int, smallest_side_length: int = 256):
    orig_shape = np.array([orig_height, orig_width])
    scaling_factor = smallest_side_length / np.min(orig_shape)
    resized_shape = np.round(orig_shape * scaling_factor)
    return (int(resized_shape[0]), int(resized_shape[1])), scaling_factor


def project_points_to_video_frame(camera_pov_points3d, camera_intrinsics, height, width):
    """Project 3d points to 2d image plane."""
    u_d = camera_pov_points3d[..., 0] / (camera_pov_points3d[..., 2] + 1e-8)
    v_d = camera_pov_points3d[..., 1] / (camera_pov_points3d[..., 2] + 1e-8)

    f_u, f_v, c_u, c_v = camera_intrinsics

    u_d = u_d * f_u + c_u
    v_d = v_d * f_v + c_v

    # Mask of points that are in front of the camera and within image boundary
    masks = camera_pov_points3d[..., 2] >= 1
    masks = masks & (u_d >= 0) & (u_d < width) & (v_d >= 0) & (v_d < height)
    return np.stack([u_d, v_d], axis=-1), masks


class Dynpose100K(Dataset):

    def __init__(
        self,
        data_root,
        crop_size=512,
    ):

        self.data_root = data_root

        # pose pickle
        self.pose_pickle = os.path.join(self.data_root, "poses.pkl")
        with open(self.pose_pickle, "rb") as f:
            self.pose_data = pickle.load(f)
        # video names
        video_root = os.path.join(self.data_root, "video")
        self.video_names = sorted(glob.glob(os.path.join(video_root, "*.mp4")))

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, index):

        video_name = self.video_names[index]
        video = decord.VideoReader(video_name)
        video = video.get_batch(range(len(video))).asnumpy()
        video = video.transpose(0, 3, 1, 2)
        video = video.astype(np.float32)
        # video 
        video = torch.from_numpy(video).float()
        # pose
        pose = self.pose_data[video_name.split("/")[-1].split(".")[0]]
        # c2w_traj
        c2w_traj = torch.eye(4)[None].repeat(len(pose), 1, 1)
        c2w_traj[:, :3, 3] = torch.from_numpy(pose[:, :3, 3]).float()
        c2w_traj[:, :3, :3] = torch.from_numpy(pose[:, :3, :3]).float()
        c2w_traj = torch.inverse(c2w_traj)
        c2w_traj = torch.inverse(c2w_traj[:1])@c2w_traj
        data = dict(
            video=video,
            pose=c2w_traj,
            c2w_traj=c2w_traj,
            video_name=video_name,
        )

        return data



if __name__ == "__main__":
    dataset = Dynpose100K(
        data_root="/mnt/bn/xyxdata/data/3d_llm/dynpose100k/lightspeed",
    )
    print(len(dataset))
    for i in range(len(dataset)):
        data = dataset[i]
        if data is None:
            print(f"data is None at index {i}")