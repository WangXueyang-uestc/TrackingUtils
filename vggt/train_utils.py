import torch
import random
import numpy as np
import inspect
import logging
import os
from collections import defaultdict
from dataclasses import field
from typing import Any, Dict, List, Optional, Tuple

import torch.optim
from collections import OrderedDict

import math

import gzip
import json
import warnings
from collections.abc import Iterable
from itertools import cycle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib import cm
import glob
import torch.nn as nn

from omegaconf import DictConfig
from torch.utils.data import BatchSampler

from models.SpaTrackV2.datasets.dataset_util import *
from torch.utils.data import ConcatDataset
from torch.utils.data import SequentialSampler
from torch.utils.data.dataset import Dataset
import psutil
import bisect

import cProfile
import pstats
import io
from models.SpaTrackV2.datasets.co3d_v2 import Co3d
from models.SpaTrackV2.datasets.GTAV import GTAV

logger = logging.getLogger(__name__)



def find_last_checkpoint(exp_dir, all_checkpoints: bool = False):

    fls = sorted(glob.glob(os.path.join(glob.escape(exp_dir), "ckpt_epoch" + "[0-9]" * 6 + ".pth")))
    if len(fls) == 0:
        return None
    elif all_checkpoints:
        return fls
    else:
        return fls[-1]

        
def record_and_print_cpu_memory_and_usage():
    """
    Records and prints detailed CPU memory usage and CPU utilization percentage
    statistics.
    """
    # Recording CPU utilization percentage over a 1-second interval
    cpu_usage_percent = psutil.cpu_percent(interval=1)

    # Recording memory usage details
    memory_stats = psutil.virtual_memory()
    total_memory_GB = memory_stats.total / (1024**3)
    available_memory_GB = memory_stats.available / (1024**3)
    used_memory_GB = memory_stats.used / (1024**3)
    memory_utilization_percentage = memory_stats.percent

    # Printing the statistics
    print("------------------------------------------------------------------")
    print(f"CPU Utilization: {cpu_usage_percent}%")
    print(f"Total Memory: {total_memory_GB:.2f} GB")
    print(f"Available Memory: {available_memory_GB:.2f} GB")
    print(f"Used Memory: {used_memory_GB:.2f} GB")
    print(f"Memory Utilization: {memory_utilization_percentage}%")
    print("------------------------------------------------------------------")


def load_model_weights(model, weights_path, device, relax_load):
    """
    Load model weights from a .bin file onto the specified device, handling the .module prefix problem for DDP.

    Args:
    model (torch.nn.Module): The PyTorch model instance.
    weights_path (str): Path to the .bin file containing the model weights.
    is_ddp (bool): Flag indicating whether the model is being used in DDP training.
    device (str): The device to load the model on ('cuda' or 'cpu').

    Returns:
    model (torch.nn.Module): Model with loaded weights.
    """
    if not os.path.isfile(weights_path):
        raise ValueError(f"Weight file not found: {weights_path}")

    is_ddp = isinstance(model, nn.parallel.DistributedDataParallel)

    # Load state dict from the file onto the specified device
    state_dict = torch.load(weights_path, map_location=device)
    # to ensure the model is loaded correctly
    if "model" in state_dict.keys():
        state_dict = state_dict["model"]
    # Handle .module prefix incompatibility for DDP models
    if is_ddp and not list(state_dict.keys())[0].startswith("module."):
        # Add 'module.' prefix to each key
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_key = "module." + k
            new_state_dict[new_key] = v
        state_dict = new_state_dict
    elif not is_ddp and list(state_dict.keys())[0].startswith("module."):
        # Remove 'module.' prefix from each key
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_key = k[7:]  # remove `module.`
            new_state_dict[new_key] = v
        state_dict = new_state_dict

    # Load the adapted state_dict into the model
    if relax_load:
        current_ckpt = model.state_dict()
        filter_ckpt = {}
        for k, v in state_dict.items():
            if k in current_ckpt:
                if current_ckpt[k].shape == v.shape:
                    filter_ckpt.update({k: v})
                else:
                    print(f"Skip loading {k}, required shape {current_ckpt[k].shape}, loaded shape {v.shape}")
        model.load_state_dict(filter_ckpt, strict=False)
    else:
        model.load_state_dict(state_dict, strict=True)

    # Ensure the model is on the correct device
    # model = model.to(device)

    return model


def build_optimizer(cfg, model, dataloader):
    if cfg.train.warmup_sche:
        if cfg.var_lr:
            # optimizer = torch.optim.AdamW(
            #     [
            #         {"params": model.base_model.pretrained.parameters(), "lr": cfg.train.lr},
            #         {"params": model.base_model.depth_head.parameters(), "lr": cfg.train.lr},
            #         {
            #             "params": [p for name, p in model.named_parameters() if all(x not in name for x in ["pretrained", "depth_head", "PoseAR"])],
            #             "lr": cfg.train.lr,
            #         },
            #         {"params": model.PoseAR.parameters(), "lr": cfg.train.lr},
            #     ]
            # )
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.Track3D.updateformer.parameters(), "lr": cfg.train.lr/10},
                    {
                        "params": [p for name, p in model.named_parameters() if all(x not in name for x in [".updateformer."])],
                        "lr": cfg.train.lr,
                    },
                ]
            )
        else:
            optimizer = torch.optim.AdamW(params=model.parameters(), lr=cfg.train.lr)
        
        cfg.train.restart_num = max(int(cfg.train.restart_step/len(dataloader)),1)
        lr_scheduler = WarmupCosineRestarts(
            optimizer=optimizer,
            T_0=cfg.train.restart_num,
            iters_per_epoch=len(dataloader),
            warmup_ratio=cfg.warmup_ratio,
            warmup_lr_init=cfg.warmup_lr_init,
            decay_T_0=cfg.train.restart_decay,
            T_num=cfg.train.epochs//cfg.train.restart_num,
        )
    else:
        if cfg.var_lr:
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.base_model.pretrained.parameters(), "lr": cfg.train.lr * 1e-1},
                    {"params": model.base_model.depth_head.parameters(), "lr": cfg.train.lr * 1e-1},
                    {
                        "params": [p for name, p in model.named_parameters() if all(x not in name for x in ["pretrained", "depth_head", "PoseAR"])],
                        "lr": cfg.train.lr,
                    },
                    {"params": model.PoseAR.parameters(), "lr": cfg.train.lr},
                ]
            )
        else:
            optimizer = torch.optim.AdamW(params=model.parameters(), lr=cfg.train.lr)
        lr_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1, end_factor=0, total_iters=len(dataloader) * 100
        )

    return optimizer, lr_scheduler


def add_colored_border(video_tensor, border_width, color=(0, 0, 255)):
    """
    Adds a colored border to a video represented as a PyTorch tensor.

    Parameters:
    video_tensor (torch.Tensor): A tensor of shape [batch_size, num_frames, num_channels, height, width].
    border_width (int): The width of the border to add.
    color (tuple): RGB values of the border color as a tuple (R, G, B).

    Returns:
    torch.Tensor: A new tensor with the colored border added, shape [batch_size, num_frames, num_channels, new_height, new_width].
    """
    # Extract original dimensions
    batch_size, num_frames, num_channels, original_height, original_width = video_tensor.shape

    # Calculate new dimensions
    new_height, new_width = original_height + 2 * border_width, original_width + 2 * border_width

    # Create new tensor filled with the specified color
    new_video_tensor = torch.zeros([batch_size, num_frames, num_channels, new_height, new_width])
    for i, c in enumerate(color):
        new_video_tensor[:, :, i, :, :] = c

    # Copy original video frames into new tensor
    new_video_tensor[
        :, :, :, border_width : border_width + original_height, border_width : border_width + original_width
    ] = video_tensor

    return new_video_tensor


def save_images_as_png(images, path_prefix=""):
    """
    Save images from a torch tensor to ordered PNG files.

    Parameters:
    - images (torch.Tensor): Tensor of images to be saved, e.g., torch.Size([10, 3, 512, 512])
    - path_prefix (str): Optional path prefix if you want to save in a specific directory or with a prefix.
    """
    # Convert tensor to PIL Image
    import torchvision.transforms as transforms
    from PIL import Image

    tensor_to_image = transforms.ToPILImage()

    for idx, img_tensor in enumerate(images):
        img = tensor_to_image(img_tensor)
        filename = f"{path_prefix}{idx:04}.png"
        img.save(filename)


def check_ni(tensor):
    return torch.isnan(tensor).any() or (~torch.isfinite(tensor)).any()



def translation_angle(tvec_gt, tvec_pred, batch_size=None):
    rel_tangle_deg = evaluate_translation_batch(tvec_gt, tvec_pred)
    rel_tangle_deg = rel_tangle_deg * 180.0 / np.pi

    if batch_size is not None:
        rel_tangle_deg = rel_tangle_deg.reshape(batch_size, -1)

    return rel_tangle_deg


def evaluate_translation_batch(t_gt, t, eps=1e-15, default_err=1e6):
    """Normalize the translation vectors and compute the angle between them."""
    t_norm = torch.norm(t, dim=1, keepdim=True)
    t = t / (t_norm + eps)

    t_gt_norm = torch.norm(t_gt, dim=1, keepdim=True)
    t_gt = t_gt / (t_gt_norm + eps)

    loss_t = torch.clamp_min(1.0 - torch.sum(t * t_gt, dim=1) ** 2, eps)
    err_t = torch.acos(torch.sqrt(1 - loss_t))

    err_t[torch.isnan(err_t) | torch.isinf(err_t)] = default_err
    return err_t


def batched_all_pairs(B, N):
    # B, N = se3.shape[:2]
    i1_, i2_ = torch.combinations(torch.arange(N), 2, with_replacement=False).unbind(-1)
    i1, i2 = [(i[None] + torch.arange(B)[:, None] * N).reshape(-1) for i in [i1_, i2_]]

    return i1, i2


def closed_form_inverse(se3):
    # se3:    Nx4x4
    # return: Nx4x4
    # inverse each 4x4 matrix
    R = se3[:, :3, :3]
    T = se3[:, 3:, :3]
    R_trans = R.transpose(1, 2)

    left_down = -T.bmm(R_trans)
    left = torch.cat((R_trans, left_down), dim=1)
    right = se3[:, :, 3:].detach().clone()
    inversed = torch.cat((left, right), dim=-1)
    return inversed


class WarmupCosineRestarts(torch.optim.lr_scheduler._LRScheduler):
    def __init__(
        self, optimizer, T_0, iters_per_epoch, T_mult=1,
          eta_min=0, warmup_ratio=0.1, warmup_lr_init=1e-7, last_epoch=-1, decay_T_0=1.0, T_num=None
    ):
        self.T_0 = T_0 * iters_per_epoch
        self.decay_T_0 = decay_T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.warmup_iters = int(T_0 * warmup_ratio * iters_per_epoch)
        self.warmup_lr_init = warmup_lr_init
        # set the base learning rate
        self.base_lrs_init = [param_group["lr"] for param_group in optimizer.param_groups]
        super(WarmupCosineRestarts, self).__init__(optimizer, last_epoch)


    def get_lr(self):
        if (self.last_epoch)%self.T_0 == 0:
            T_decay = self.last_epoch//self.T_0
            self.base_lrs = [base_lrs * self.decay_T_0**T_decay for base_lrs in self.base_lrs_init]
            print(f"========= decay base_lr to {self.base_lrs}, T_decay={T_decay} ==========")
        if self.T_mult == 1:
            i_restart = self.last_epoch // self.T_0
            T_cur = self.last_epoch - i_restart * self.T_0
        else:
            n = int(math.log((self.last_epoch / self.T_0 * (self.T_mult - 1) + 1), self.T_mult))
            T_cur = self.last_epoch - self.T_0 * (self.T_mult**n - 1) // (self.T_mult - 1)

        # if T_cur < self.warmup_iters:
        #     warmup_ratio = T_cur / self.warmup_iters
        #     return [self.warmup_lr_init + (base_lr - self.warmup_lr_init) * warmup_ratio for base_lr in self.base_lrs]
        if T_cur < self.warmup_iters:
            return [
                self.warmup_lr_init + (base_lr - self.warmup_lr_init) * (1 - math.cos(math.pi * T_cur / self.warmup_iters)) / 2
                for base_lr in self.base_lrs
            ]
        else:
            T_cur_adjusted = T_cur - self.warmup_iters
            T_i = self.T_0 - self.warmup_iters
            return [
                self.eta_min + (base_lr - self.eta_min) * (1 + math.cos(math.pi * T_cur_adjusted / T_i)) / 2
                for base_lr in self.base_lrs
            ]


class FixBatchSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, dataset_len=1024, batch_size=64, max_images=128, images_per_seq=(3, 20)):
        self.dataset = dataset
        self.max_images = max_images
        self.images_per_seq = list(range(images_per_seq[0], images_per_seq[1]))
        self.num_sequences = len(self.dataset)
        self.dataset_len = dataset_len
        self.batch_size = 64
        self.fix_images_per_seq = True

    def _capped_random_choice(self, x, size, replace: bool = True):
        len_x = x if isinstance(x, int) else len(x)
        if replace:
            return np.random.choice(x, size=size, replace=len_x < size)
        else:
            return np.random.choice(x, size=min(size, len_x), replace=False)

    def __iter__(self):
        for batch_idx in range(self.dataset_len):
            # NOTE batch_idx is never used later
            # print(f"process {batch_idx}")
            if self.fix_images_per_seq:
                n_per_seq = 10
            else:
                n_per_seq = np.random.choice(self.images_per_seq)

            n_seqs = self.batch_size

            chosen_seq = self._capped_random_choice(self.num_sequences, n_seqs)
            # print(f"get the chosen_seq for {batch_idx}")

            batches = [(bidx, n_per_seq) for bidx in chosen_seq]
            # print(f"yield the batches for {batch_idx}")
            yield batches

    def __len__(self):
        return self.dataset_len
    