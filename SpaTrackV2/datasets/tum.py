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
import PIL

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


class TumData(Dataset):

    def __init__(
        self,
        data_root,
        crop_size=512,
    ):

        self.data_root = data_root
        self.scene_list = [scene for scene in os.listdir(self.data_root) if os.path.isdir(os.path.join(self.data_root, scene)) and scene.startswith("rgbd")]
        self.scene_list = sorted(self.scene_list)

    def __len__(self):
        return len(self.scene_list)

    def __getitem__(self, index):

        scene_name = self.scene_list[index]
        rgb_files = glob.glob(os.path.join(self.data_root, scene_name, "rgb_90", "*.png"))
        rgb_files = sorted(rgb_files)
        pose_files = os.path.join(self.data_root, scene_name, "groundtruth_90.txt")
        video = [PIL.Image.open(file) for file in rgb_files]
        video = np.stack(video, axis=0)
        video = video.transpose(0, 3, 1, 2)
        video = video.astype(np.float32)
        # video 
        video = torch.from_numpy(video).float()
        # pose
        pose = np.loadtxt(pose_files)

        data = dict(
            video=video,
            pose=torch.from_numpy(pose).float(),
            video_name=scene_name,
        )

        return data



if __name__ == "__main__":
    dataset = TumData(
        data_root="/mnt/bn/xyxdata/home/codes/my_projs/monst3r/data/tum",
    )
    print(len(dataset))
    for i in range(len(dataset)):
        data = dataset[i]
        if data is None:
            print(f"data is None at index {i}")