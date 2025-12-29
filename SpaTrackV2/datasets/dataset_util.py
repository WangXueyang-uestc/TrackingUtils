import gzip
import json
import os.path as osp
import random
import os

import numpy as np
import torch
from PIL import Image, ImageFile

from torch.utils.data import Dataset
from torchvision import transforms
from typing import List, Optional, Tuple, Union
from torchvision.transforms.functional import _get_perspective_coeffs

from io import BytesIO

from torch import Tensor

from multiprocessing import Pool
import tqdm

import decord
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Any, Optional
from dataclasses import asdict
import torchvision.transforms.functional as F
import math
import cv2
import io
import copy
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    from pcache_fileio import fileio
except Exception:
    fileio = None
try:
    import fsspec
    PCACHE_HOST = "vilabpcacheproxyi-pool.cz50c.alipay.com"
    PCACHE_PORT = 39999
    pcache_kwargs = {"host": PCACHE_HOST, "port": PCACHE_PORT}
    pcache_fs = fsspec.filesystem("pcache", pcache_kwargs=pcache_kwargs)
except Exception:
    fsspec = None
from scipy.optimize import fsolve
from scipy.special import lambertw

def logsig_fn(x):
    log_space = torch.log(x.abs().clamp(min=1e-6))
    sigmoid = torch.sigmoid(log_space)
    return (sigmoid*log_space)*torch.sign(sigmoid*log_space)*torch.sign(x), torch.sign(sigmoid*log_space)

def inv_logsig_fn_k0(y_inp):
    if isinstance(y_inp, torch.Tensor):
        y = y_inp.detach().cpu().numpy()
    return torch.from_numpy(y+lambertw(y*np.exp(-y), k=0, tol=1e-8).real).to(y_inp.device).to(y_inp.dtype)

def inv_logsig_fn_k1(y_inp):
    if isinstance(y_inp, torch.Tensor):
        y = y_inp.detach().cpu().numpy()
    return torch.from_numpy(y+lambertw(y*np.exp(-y), k=1, tol=1e-16).real).to(y_inp.device).to(y_inp.dtype)

def inv_logsig_fn(y_inp):
    if isinstance(y_inp, torch.Tensor):
        y = y_inp.detach().cpu().numpy()
    # pos_solution = inv_logsig_fn_k0(y)
    # neg_solution = inv_logsig_fn_k1(y)
    return torch.from_numpy(y+lambertw(y*np.exp(-y), k=0, tol=1e-8).real).to(y_inp.device).to(y_inp.dtype)


def npz_loader(path):
    if (fileio is not None)&("pcache" in path):
        max_try = 30
        for i in range(max_try):
            try:
                metadata = {}
                path = path.replace("pcache://vilabpcacheproxyi-pool.cz50c.alipay.com:39999/", "/")
                with pcache_fs.open(path, 'rb') as f:
                    file_content = f.read()
                    with io.BytesIO(file_content) as bio:
                        input_metadata = np.load(bio)
                        keys = list(input_metadata.keys())
                        for key in keys:
                            metadata.update({key: input_metadata[key]})
                break
            except Exception as e:
                print(f"Try {i} failed with {e}")
                if i == max_try - 1:
                    raise e
    else:
        metadata = {}
        with open(path, 'rb') as f:
            file_content = f.read()
            with io.BytesIO(file_content) as bio:
                input_metadata = np.load(bio)
                keys = list(input_metadata.keys())
                for key in keys:
                    metadata.update({key: input_metadata[key]})
    return metadata

def npy_loader(path):
    if (fileio is not None)&("pcache" in path):
        max_try = 30
        for i in range(max_try):
            try:
                metadata = None
                path = path.replace("pcache://vilabpcacheproxyi-pool.cz50c.alipay.com:39999/", "/")
                with pcache_fs.open(path, 'rb') as f:
                    metadata = np.load(f)
                break
            except Exception as e:
                print(f"Try {i} failed with {e}")
                if i == max_try - 1:
                    raise e
    else:
        metadata = None
        with open(path, 'rb') as f:
            metadata = np.load(f)
    return metadata

def read_video(video_path, interval=1):
    """ Read a video file using decord.
    """
    if "pcache" in video_path:
        video_path = video_path.replace("pcache://vilabpcacheproxyi-pool.cz50c.alipay.com:39999/", "/")
        max_try = 30
        for i in range(max_try):
            try:
                with pcache_fs.open(video_path, 'rb') as file:
                    vr = decord.VideoReader(file)
                    idxs = range(0, len(vr))
                    video = vr.get_batch(idxs).asnumpy()
                break
            except Exception as e:
                print(f"Try {i} failed with {e}")
                if i == max_try - 1:
                    raise e
    else:
        vr = decord.VideoReader(video_path)
        idxs = range(0, len(vr))
        video = vr.get_batch(idxs).asnumpy()
    return video

def imread_cv2(path, options=cv2.IMREAD_COLOR):
    """ Open an image or a depthmap with opencv-python.
    """
    if path.endswith(('.exr', 'EXR')):
        options = cv2.IMREAD_ANYDEPTH
        
    # 使用open读取文件内容
    with open(path, 'rb') as file:
        file_data = file.read()

    # 将读取的内容转换为NumPy数组
    nparr = np.frombuffer(file_data, np.uint8)

    # 使用cv2.imdecode解码图像
    img = cv2.imdecode(nparr, options)
    
    if img is None:
        raise IOError(f'Could not load image={path} with {options=}')
    
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    return img


def _apply_video_random_aug(images: torch.Tensor,
                            mask_prob: float = 0.35,
                            max_masks_per_frame: int = 4,
                            noise_prob: float = 0.5,
                            noise_sigma_range=(2.0/255.0, 12.0/255.0),
                            cutout_size_range=(0.1, 0.4)) -> torch.Tensor:
    """Apply per-frame random masks (cutout) and Gaussian noise to a video tensor.

    Args:
        images: Tensor [T, 3, H, W], uint8 in [0,255] or float in [0,1].
    Returns:
        Augmented images with same shape/dtype.
    """
    if images.numel() == 0:
        return images

    orig_dtype = images.dtype
    # normalize to [0,1] float for augmentation
    if images.dtype.is_floating_point:
        img = images.clamp(0, 1).to(torch.float32)
    else:
        img = images.to(torch.float32) / 255.0

    T, C, H, W = img.shape
    device = img.device

    # # Random rectangular masks (cutout)
    # if random.random() < mask_prob and H > 0 and W > 0:
    #     num_masks = random.randint(1, max_masks_per_frame)
    #     for _ in range(num_masks):
    #         cutout_rel = random.uniform(*cutout_size_range)
    #         ch = max(1, int(H * cutout_rel))
    #         cw = max(1, int(W * cutout_rel))
    #         top = torch.randint(low=0, high=max(1, H - ch + 1), size=(T,), device=device)
    #         left = torch.randint(low=0, high=max(1, W - cw + 1), size=(T,), device=device)
    #         # either zero or random color fill per frame
    #         rand_color = torch.rand((T, C, 1, 1), device=device)
    #         for t in range(T):
    #             fill = 0.0 if (t % 2 == 0) else rand_color[t]
    #             img[t, :, top[t]:top[t]+ch, left[t]:left[t]+cw] = fill

    # Additive Gaussian noise
    if random.random() < noise_prob:
        sigma = random.uniform(*noise_sigma_range)
        noise = torch.randn_like(img) * sigma
        img = (img + noise).clamp(0.0, 1.0)

    # back to original dtype/range
    if orig_dtype.is_floating_point:
        out = img.to(orig_dtype)
    else:
        out = (img * 255.0).round().clamp(0, 255).to(orig_dtype)

    # Optional GIF export for quick visualization
    # Enable by setting env var: SPATRACK_SAVE_AUG_GIF=/path/to/out.gif
    # import pdb; pdb.set_trace()
    # gif_path = os.environ.get("SPATRACK_SAVE_AUG_GIF", None)
    # if gif_path is not None and random.random() < 0.05:
    #     _export_tensor_video_as_gif(out, gif_path, fps=int(os.environ.get("SPATRACK_GIF_FPS", 8)))
    return out


def _export_tensor_video_as_gif(video_tensor: torch.Tensor, path: str, fps: int = 8):
    """Save a video tensor [T, C, H, W] as a GIF at path.
    Safe for uint8 [0,255] or float in [0,1].
    """
    try:
        import imageio
    except Exception:
        return
    if video_tensor.dim() != 4 or video_tensor.shape[1] not in (1, 3):
        return
    frames = video_tensor.detach().cpu()
    if frames.dtype.is_floating_point:
        frames = (frames.clamp(0, 1) * 255.0).round().to(torch.uint8)
    frames = frames.permute(0, 2, 3, 1).numpy()  # T H W C
    try:
        imageio.mimsave(path, frames, duration=max(1e-3, 1.0 / max(1, fps)))
    except Exception:
        pass

def filter_video_depth(
        depths: np.array,
):
    """ Filter the depth map.
    """
    depths = depths.astype(np.float32)
    depths[depths == np.nan] = 0.0
    depths[depths > 1e3] = 0.0
    mask = depths != 0.0
    t_95 = np.percentile(depths[mask], 95)
    depths[depths > t_95] = 0.0
    t_5 = np.percentile(depths[mask], 5)
    depths[depths < t_5] = 0.0
    return depths

def resize_crop_video(
        images: np.array,
        depths: np.array = None, 
        intrinsics: np.array = None,
        resolution: int = 224,
        traj_3d: torch.tensor = None,
        dyn_res: bool = False,
        ):
    """ Resize and crop a video to a given resolution.
    Args:
        images: T H W 3
        depths: T H W
        intrinsics: T 3 3
    """
    images = torch.from_numpy(images).permute(0, 3, 1, 2) # T 3 H W
    if depths is not None:
        depths = torch.from_numpy(depths).unsqueeze(1) # T 1 H W
    
    # Resize the video
    H, W = images.shape[2], images.shape[3]
    # import ipdb; ipdb.set_trace()
    if H > W:
        ratio_wh = min(H/W, 2)  #np.random.uniform(3/4, 1) # 3,4 -> 4,3
        res_w, res_h = resolution, int(resolution * ratio_wh)
    elif W > H:
        ratio_wh = min(W/H, 2)  #np.random.uniform(1, 4/3) # 4,3 -> 3,4
        res_w, res_h = int(resolution * ratio_wh), resolution 
    else:
        res_h, res_w = resolution, resolution
        # 正方形时，两边都向下量化到 14 的倍数（至少 14）
        res_h = max(14, (res_h // 14) * 14)
        res_w = max(14, (res_w // 14) * 14)
    
    if dyn_res == False:
        # 强制方形，并向下量化成 14 的倍数（至少 14）
        res_h, res_w = resolution, resolution
        res_h = max(14, (res_h // 14) * 14)
        res_w = max(14, (res_w // 14) * 14)
    # import ipdb; ipdb.set_trace()
    if intrinsics is not None:
        cx, cy = intrinsics[0, :2, 2].round().astype(int)
    else:
        cx, cy = W // 2, H // 2
    
    min_margin_x = min(cx, W-cx)
    min_margin_y = min(cy, H-cy)
    if intrinsics is not None:
        intrinsics = torch.from_numpy(intrinsics) # T 3 3
    # make sure the principal point is on the center of the image
    l, t = cx - min_margin_x, cy - min_margin_y
    r, b = cx + min_margin_x, cy + min_margin_y
    # import ipdb; ipdb.set_trace()
    images = F.crop(images, t, l, b-t, r-l)
    if depths is not None:
        depths = F.crop(depths, t, l, b-t, r-l)
    if intrinsics is not None:
        intrinsics[:, 0, 2] -= l
        intrinsics[:, 1, 2] -= t
    if traj_3d is not None:
        traj_3d[..., 0] -= l
        traj_3d[..., 1] -= t
    # Resize the video
    H, W = images.shape[2], images.shape[3]
    factor = resolution / min(H, W) * np.random.uniform(1.1, 1.2)
    # factor = resolution / min(H, W)
    new_H, new_W = int(H * factor), int(W * factor)
    images = F.resize(images, (new_H, new_W), antialias=True)
    if depths is not None:
        depths = F.resize(depths, (new_H, new_W), antialias=True, interpolation=Image.NEAREST)
    if intrinsics is not None:
        intrinsics[:, 0, :] *= factor
        intrinsics[:, 1, :] *= factor
    if traj_3d is not None:
        traj_3d[..., :2] *= factor
    # Crop the video
    H, W = images.shape[2], images.shape[3]
    l = (W - res_w) // 2
    t = (H - res_h) // 2
    if l < 0 or t < 0:
        print("Warning: the video is too small to be cropped.")
        print(H, W, res_h, res_w)
    # import ipdb; ipdb.set_trace()
    assert l >= 0 and t >= 0
    images = F.crop(images, t, l, res_h, res_w)
    if depths is not None:
        depths = F.crop(depths, t, l, res_h, res_w)
    if intrinsics is not None:
        intrinsics[:, 0, 2] -= l
        intrinsics[:, 1, 2] -= t

    if traj_3d is not None:
        traj_3d[..., 0] -= l
        traj_3d[..., 1] -= t
        # Apply augmentation (random masks and noise) on the video frames
        # images = _apply_video_random_aug(images)
        return images, depths, intrinsics, traj_3d
    
    # Apply augmentation (random masks and noise) on the video frames
    # images = _apply_video_random_aug(images)
    return images, depths, intrinsics


def batch_perspective_images_and_points(images, points_batch, distortion_scale=0.5, p=0.15):
    """perspective a batch of images and points by random angles within angle_range."""
    perspectived_images = []
    perspectived_points_list = []

    # import pdb;pdb.set_trace()

    for i in range(images.size(0)):
        if random.random() < p:
            perspectived_image, perspectived_points = perspective_image_and_points(
                images[i], points_batch[i], distortion_scale
            )
        else:
            perspectived_image = images[i]
            perspectived_points = points_batch[i]
        perspectived_images.append(perspectived_image.unsqueeze(0))  # Add batch dimension
        perspectived_points_list.append(perspectived_points.unsqueeze(0))  # Add batch dimension

    # Concatenate results to get back into Bx3xHxW and BxNx2 formats
    perspectived_images_batch = torch.cat(perspectived_images, dim=0)
    perspectived_points_batch = torch.cat(perspectived_points_list, dim=0)

    # NOTE It assumes all the images have the same shape here
    h, w = images.shape[2], images.shape[3]  # Use the common height and width
    inside_image_flag = (
        (perspectived_points_batch[..., 0] >= 0)
        & (perspectived_points_batch[..., 0] < w)
        & (perspectived_points_batch[..., 1] >= 0)
        & (perspectived_points_batch[..., 1] < h)
    )

    return perspectived_images_batch, perspectived_points_batch, inside_image_flag


def perspective_image_and_points(image, points, distortion_scale=0.3):
    oh, ow = image.shape[-2:]  # Corrected line
    dtype = points.dtype
    device = points.device
    startpoints, endpoints = transforms.RandomPerspective(distortion_scale=distortion_scale).get_params(
        ow, oh, distortion_scale
    )
    transformed_img = F.perspective(image, startpoints, endpoints, interpolation=transforms.InterpolationMode.BILINEAR)

    coeffs = _get_perspective_coeffs(startpoints, endpoints)

    transformation_matrix = torch.tensor(
        [[coeffs[0], coeffs[1], coeffs[2]], [coeffs[3], coeffs[4], coeffs[5]], [coeffs[6], coeffs[7], 1]],
        dtype=dtype,
        device=device,
    )

    transformation_matrix = torch.inverse(transformation_matrix)

    ones = torch.ones(points.shape[0], 1, dtype=dtype, device=device)
    points_homogeneous = torch.cat([points, ones], dim=1)
    transformed_points_homogeneous = torch.mm(points_homogeneous, transformation_matrix.t())
    transformed_points = transformed_points_homogeneous[:, :2] / (
        transformed_points_homogeneous[:, 2].unsqueeze(1) + 1e-8
    )

    return transformed_img, transformed_points


#################################################################################################


def batch_rotate_images_and_points(images, points_batch, angle_range=30, p=0.15):
    """Rotate a batch of images and points by random angles within angle_range."""
    angle_range = (-angle_range, angle_range)
    
    rotated_images = []
    rotated_points_list = []

    for i in range(images.size(0)):
        if random.random() < p:
            rotated_image, rotated_points = rotate_image_and_points(images[i], points_batch[i], angle_range)
        else:
            rotated_image = images[i]
            rotated_points = points_batch[i]
        rotated_images.append(rotated_image.unsqueeze(0))  # Add batch dimension
        rotated_points_list.append(rotated_points.unsqueeze(0))  # Add batch dimension

    # Concatenate results to get back into Bx3xHxW and BxNx2 formats
    rotated_images_batch = torch.cat(rotated_images, dim=0)
    rotated_points_batch = torch.cat(rotated_points_list, dim=0)

    # NOTE It assumes all the images have the same shape here
    h, w = images.shape[2], images.shape[3]  # Use the common height and width
    inside_image_flag = (
        (rotated_points_batch[..., 0] >= 0)
        & (rotated_points_batch[..., 0] < w)
        & (rotated_points_batch[..., 1] >= 0)
        & (rotated_points_batch[..., 1] < h)
    )

    return rotated_images_batch, rotated_points_batch, inside_image_flag


def rotate_image_and_points(image, points, angle_range=(-60, 60), p=0.2):
    """Rotate an image and points by a random angle within angle_range."""
    # Generate a random angle for rotation
    angle = torch.FloatTensor(1).uniform_(*angle_range).item()
    # Rotate image
    rotated_image = F.rotate(image, angle)

    # Calculate rotation matrix
    angle_rad = math.radians(angle)
    rotation_matrix = torch.tensor(
        [[math.cos(angle_rad), -math.sin(angle_rad)], [math.sin(angle_rad), math.cos(angle_rad)]]
    )

    # Adjust points to have the center of image as origin
    h, w = image.shape[1:]  # Assuming image shape is CxHxW
    center = torch.tensor([w / 2, h / 2])
    points_centered = points - center

    # Rotate points
    # rotated_points = torch.mm(points_centered, rotation_matrix.t()) + center

    rotated_points = torch.mm(points_centered, rotation_matrix) + center

    return rotated_image, rotated_points


@dataclass(eq=False)
class SfMData:
    """
    Dataclass for storing video tracks data.
    """

    frames: Optional[torch.Tensor] = None  # B, N, C, H, W
    rot: Optional[torch.Tensor] = None
    trans: Optional[torch.Tensor] = None
    fl: Optional[torch.Tensor] = None
    pp: Optional[torch.Tensor] = None
    tracks: Optional[torch.Tensor] = None
    points: Optional[torch.Tensor] = None
    visibility: Optional[torch.Tensor] = None
    seq_name: Optional[str] = None
    frame_num: Optional[int] = None
    frame_idx: Optional[torch.Tensor] = None
    crop_params: Optional[torch.Tensor] = None


# def collate_fn_sfm(batch):
#     frames = torch.stack([b.frames for b in batch if b.frames is not None], dim=0) if any(b.frames is not None for b in batch) else None
#     rot = torch.stack([b.rot for b in batch if b.rot is not None], dim=0) if any(b.rot is not None for b in batch) else None
#     trans = torch.stack([b.trans for b in batch if b.trans is not None], dim=0) if any(b.trans is not None for b in batch) else None
#     fl = torch.stack([b.fl for b in batch if b.fl is not None], dim=0) if any(b.fl is not None for b in batch) else None
#     pp = torch.stack([b.pp for b in batch if b.pp is not None], dim=0) if any(b.pp is not None for b in batch) else None
#     tracks = torch.stack([b.tracks for b in batch if b.tracks is not None], dim=0) if any(b.tracks is not None for b in batch) else None
#     points = torch.stack([b.points for b in batch if b.points is not None], dim=0) if any(b.points is not None for b in batch) else None
#     visibility = torch.stack([b.visibility for b in batch if b.visibility is not None], dim=0) if any(b.visibility is not None for b in batch) else None
#     seq_name = [b.seq_name for b in batch if b.seq_name is not None]
#     frame_num = [b.frame_num for b in batch if b.frame_num is not None]
#     frame_idx = torch.stack([b.frame_idx for b in batch if b.frame_idx is not None], dim=0) if any(b.frame_idx is not None for b in batch) else None
#     crop_params = torch.stack([b.crop_params for b in batch if b.crop_params is not None], dim=0) if any(b.crop_params is not None for b in batch) else None

#     # Handling lists or single values for non-tensor fields
#     seq_name = seq_name[0] if len(seq_name) == 1 else seq_name
#     frame_num = frame_num[0] if len(frame_num) == 1 else frame_num

#     return SfMData(
#         frames=frames,
#         rot=rot,
#         trans=trans,
#         fl=fl,
#         pp=pp,
#         tracks=tracks,
#         points=points,
#         visibility=visibility,
#         seq_name=seq_name,
#         frame_num=frame_num,
#         frame_idx=frame_idx,
#         crop_params=crop_params,
#     )


def collate_fn_sfm(batch):
    """
    Collate function for SfMData during training.
    """
    sfm_data_list = batch

    # Convert the first SfMData instance to a dictionary to get the keys
    keys = asdict(sfm_data_list[0]).keys()

    # Initialize an empty dictionary to store the stacked tensors
    stacked_tensors = {}

    # Iterate over the keys and stack the tensors
    for key in keys:
        # Check if any attribute is None for the given key
        if any(getattr(b, key) is None for b in sfm_data_list):
            # Handle the None case here (skip, provide a default value, etc.)
            # For this example, we'll simply skip this key
            # print(f"Skipping {key} due to None values")
            continue

        attr = getattr(sfm_data_list[0], key)
        if isinstance(attr, torch.Tensor):
            # Stack tensor attributes
            try:
                stacked_tensors[key] = torch.stack([getattr(b, key) for b in sfm_data_list], dim=0)
            except:
                for b in sfm_data_list:
                    print(b["seq_name"])
                # print(batch["seq_name"])
        elif isinstance(attr, str):
            # Handle string attributes
            stacked_tensors[key] = [getattr(b, key) for b in sfm_data_list]
        else:
            pass

    # Convert the dictionary back to an SfMData instance
    sfm_data_stacked = SfMData(**stacked_tensors)

    return sfm_data_stacked


def select_top_and_sample(points_tensor, visibility, visibility_num, top_percent, sample_count, name=None):
    """
    Select the top `top_percent` of points based on `visibility_num` and then randomly sample `sample_count` points.

    Args:
    - points_tensor (torch.Tensor): The tensor containing the points. Shape: [batch_size, total_points, dimensions]
    - visibility_num (torch.Tensor): The tensor containing the visibility numbers. Shape: [total_points]
    - top_percent (float): The percentage of top points to consider (between 0 and 1).
    - sample_count (int): The number of points to randomly sample from the top points.

    Returns:
    - selected_points (torch.Tensor): The selected points. Shape: [batch_size, sample_count, dimensions]
    - selected_visibility (torch.Tensor): The selected visibility numbers. Shape: [sample_count]
    """
    # Calculate the number of samples corresponding to the top percentage
    top_count = int(top_percent * visibility_num.shape[0])
    # Get the top `top_count` indices based on visibility_num
    top_indices = torch.topk(visibility_num, top_count, largest=True)[1]

    filtered_top_indices = top_indices[visibility[0, top_indices]]

    if len(filtered_top_indices) == 0:
        # print(f"{name} fails")

        # Step 1: Filter all points based on visibility at the first frame
        all_visible_indices = torch.nonzero(visibility[0, :], as_tuple=True)[0]

        if len(all_visible_indices) == 0:
            # print(f"{name} STILL fails")
            top_indices = top_indices
        else:
            top_indices = all_visible_indices
    else:
        top_indices = filtered_top_indices

    # Check if there are enough unique indices to meet sample_count
    if len(top_indices) == 0:
        # for _ in range(100):
        print(f"Scene {name} so wrong")
        print(points_tensor.shape)
        print(visibility.shape)
            
        return None, None, None
        top_indices = torch.arange(top_count)
    elif top_indices.shape[0] < sample_count:
        avai_point_num = len(top_indices)
        repeats = sample_count // avai_point_num
        remainder = sample_count % avai_point_num

        top_indices = torch.cat([top_indices] * repeats + [top_indices[:remainder]], dim=0)

    
    # Randomly permute these top indices
    random_permuted_indices = torch.randperm(top_indices.shape[0])

    # Select `sample_count` indices randomly from the top indices
    random_sample_indices = top_indices[random_permuted_indices[:sample_count]]

    # Select the corresponding points_tensor entries
    selected_points = points_tensor[:, random_sample_indices, :]

    # Get the corresponding visibility_num values
    # selected_visibility = visibility_num[random_sample_indices]

    selected_visibility = visibility[:, random_sample_indices]

    return selected_points, selected_visibility, random_sample_indices


def stratum_sample(first_depth_tensor, ratio, first_depth, grid_size):
    H, W = first_depth.shape[0:2]
    stratum_height, stratum_width = H // grid_size, W // grid_size

    sampled_indices = []

    for i in range(grid_size):
        for j in range(grid_size):
            y_min, y_max = i * stratum_height, (i + 1) * stratum_height
            x_min, x_max = j * stratum_width, (j + 1) * stratum_width

            # Get the indices of points in the current stratum
            stratum_indices = (
                (first_depth_tensor[:, 1] >= y_min)
                & (first_depth_tensor[:, 1] < y_max)
                & (first_depth_tensor[:, 0] >= x_min)
                & (first_depth_tensor[:, 0] < x_max)
            )

            stratum_points_indices = torch.where(stratum_indices)[0]

            # Randomly sample a fixed percentage of points from the current stratum
            num_sampled_points = int(len(stratum_points_indices) * ratio)
            sampled_stratum_indices = stratum_points_indices[
                torch.randperm(len(stratum_points_indices))[:num_sampled_points]
            ]

            sampled_indices.append(sampled_stratum_indices)

    # Concatenate the list of sampled indices into a single tensor and use it to index first_depth_tensor
    sampled_indices_tensor = torch.cat(sampled_indices)
    sampled_tensor = first_depth_tensor[sampled_indices_tensor]

    return sampled_tensor


def sanitize_coordinates(coordinates, crop_dims):
    # Ensure coordinates are within the valid range
    coordinates = coordinates.round().long()
    return coordinates


def safe_indexing(cur_depth, cur_screen):
    # Get the dimensions of cur_depth
    crop_dims = torch.tensor(cur_depth.shape, dtype=torch.float32)
    # Split cur_screen into its two coordinate components
    y_coords, x_coords = cur_screen[:, 1], cur_screen[:, 0]
    # Sanitize the coordinates
    y_coords = sanitize_coordinates(y_coords, crop_dims[0])
    x_coords = sanitize_coordinates(x_coords, crop_dims[1])

    # Create a mask of valid indices
    valid_mask = (y_coords >= 0) & (y_coords < crop_dims[0]) & (x_coords >= 0) & (x_coords < crop_dims[1])

    # Prepare the result tensor, initialize with inf
    result = torch.full_like(y_coords, float("inf"), dtype=torch.float32)

    # Use the mask to index into cur_depth or set values to inf
    result[valid_mask] = cur_depth[y_coords[valid_mask], x_coords[valid_mask]]

    return result, valid_mask

