import os
import os.path as osp
import re
import numpy as np
import torch
import cv2
from PIL import Image

from models.SpaTrackV2.datasets.base_sfm_dataset import BaseSfMViewDataset
from models.SpaTrackV2.datasets.dataset_util import imread_cv2, npz_loader, resize_crop_video
from models.SpaTrackV2.utils.visualizer import Visualizer
from models.SpaTrackV2.models.utils import matrix_to_quaternion


class RobotWin(BaseSfMViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.scene_list = []
        # camera_types = ['head_camera', 'front_camera', 'left_camera', 'right_camera']
        camera_types = ['head_camera', 'front_camera']
        # camera_types = ['left_camera']
        for dirpath, dirnames, filenames in os.walk(self.ROOT):
            # print(dirpath)
            # if 'microwave' in dirpath:
            #     continue
            if (any(cam_type in dirpath for cam_type in camera_types)) and ("camera_params.npz" in filenames) and ("tracks.npz" in filenames):
                self.scene_list.append(dirpath)
        self.scene_list.sort()

    def __len__(self):
        return len(self.scene_list)

    def _get_views(self, idx, resolution, rng):
        scene = self.scene_list[idx]

        cam_npz = osp.join(scene, "camera_params.npz")
        trk_npz = osp.join(scene, "tracks.npz")
        cam = npz_loader(cam_npz)
        K = cam["camera_ixts"]
        E = cam["camera_exts"]
        tracks_dict = npz_loader(trk_npz)
        tracks_all = tracks_dict["tracks"]
        is_static = tracks_dict["is_static"]

        F = K.shape[0]
        rgb_dir = osp.join(scene, "rgb")
        depth_dir = osp.join(scene, "depth")

        # 最多重试 10 次采样；若仍无有效轨迹，则返回全零轨迹
        max_retries = 10
        last_rgbs = None
        last_depths = None
        last_intrs = None
        last_extrs_np = None

        traj_3d = None
        vis = None
        is_static_sel = None

        for _ in range(max_retries):
            # 采样 stride 和起始帧，确保 stride >= 1
            # low = max(1, F // self.num_views // 3)
            # high = max(1, F // self.num_views)
            low = 2
            high = 3
            if F >= 300:
                low *= min(1, F // 300 // 2)
                high *= min(1, F // 300)
            stride = int(np.random.uniform(low, max(low + 1, high)))
            stride = max(1, stride)
            start = int(np.random.choice(np.arange(0, max(F - stride * self.num_views, 1))))
            img_idxs = np.arange(start, start + stride * self.num_views, stride).clip(0, F - 1).astype(int)

            # 读取图像与深度
            rgbs_np = []
            depths_np = []
            for i in img_idxs:
                img_path = osp.join(rgb_dir, f"{i:06d}.png")
                dep_path = osp.join(depth_dir, f"{i:06d}.png")
                img = imread_cv2(img_path)
                dep = imread_cv2(dep_path, options=cv2.IMREAD_UNCHANGED)
                dep = dep.astype(np.float32) / 1000.0
                rgbs_np.append(img)
                depths_np.append(dep)
            rgbs_np = np.stack(rgbs_np, axis=0)
            depths_np = np.stack(depths_np, axis=0)

            # 随机采样轨迹子集
            N_total = tracks_all.shape[1]
            sample_N = min(N_total, N_total)
            t_idx = np.random.choice(N_total, sample_N, replace=False).astype(int)
            traj_3d_np = tracks_all[img_idxs][:, t_idx, :3]
            vis_np = tracks_all[img_idxs][:, t_idx, 3]
            is_static_np = is_static[t_idx]

            intrinsics_np = K[img_idxs]
            extrinsics_np = E[img_idxs]

            # 转 torch 并裁剪/缩放到目标分辨率
            traj_3d_t = torch.from_numpy(traj_3d_np)
            vis_t = torch.from_numpy(vis_np.astype(bool))
            is_static_t = torch.from_numpy(is_static_np.astype(bool))
            rgbs_t, depths_t, Intrs_t, traj_3d_t = resize_crop_video(rgbs_np, depths_np, intrinsics_np, resolution[0], traj_3d_t)

            # 过滤不可见与画幅外点
            if traj_3d_t.sum() != 0:
                traj_2d = traj_3d_t[..., :2]
                H_, W_ = rgbs_t.shape[-2:]
                in_scope = (traj_2d[..., 0] > 0) & (traj_2d[..., 0] < W_) & (traj_2d[..., 1] > 0) & (traj_2d[..., 1] < H_)
                vis_t = vis_t & in_scope
                mask_vis = vis_t.sum(dim=0) > 0
                traj_3d_t = traj_3d_t[:, mask_vis]
                vis_t = vis_t[:, mask_vis]
                is_static_t = is_static_t[mask_vis]
                if traj_3d_t.shape[1] != sample_N:
                    pad_num = sample_N - traj_3d_t.shape[1]
                    if pad_num > 0 and traj_3d_t.shape[1] > 0:
                        traj_3d_t = torch.cat([traj_3d_t, traj_3d_t[:, :1].repeat(1, pad_num, 1)], dim=1)
                        vis_t = torch.cat([vis_t, vis_t[:, :1].repeat(1, pad_num)], dim=1)
                        is_static_t = torch.cat([is_static_t, is_static_t[:1].repeat(pad_num)], dim=0)

            # 若当前采样有效（存在轨迹），保存并跳出；否则继续重试
            last_rgbs, last_depths, last_intrs, last_extrs_np = rgbs_t, depths_t, Intrs_t, extrinsics_np
            traj_3d, vis, is_static_sel = traj_3d_t, vis_t, is_static_t
            if traj_3d.shape[1] > 0:
                break

        # 若 10 次仍无有效轨迹，构造全零轨迹
        if traj_3d is None or traj_3d.shape[1] == 0:
            T = last_rgbs.shape[0]
            N_zero = self.track_num
            traj_3d = torch.zeros((T, N_zero, 3), dtype=torch.float32)
            vis = torch.zeros((T, N_zero), dtype=torch.bool)

        # 之后逻辑基于最后一次采样的图像/深度/内外参
        Extrs = torch.from_numpy(last_extrs_np).float()
        camera_poses = torch.inverse(Extrs)

        focal0 = last_intrs[:, 0, 0] / resolution[0]
        focal1 = last_intrs[:, 1, 1] / resolution[0]
        focal = (focal0.unsqueeze(1) + focal1.unsqueeze(1)) / 2
        camera_poses = torch.inverse(camera_poses[:1]) @ camera_poses

        # Robust radius: use positive-depth pixels only, and clamp to epsilon
        pos_mask = last_depths[:, 0] > 0
        if torch.any(pos_mask):
            Radius = torch.quantile(last_depths[:, 0][pos_mask], 0.95).clamp(min=1e-6)
        else:
            Radius = torch.tensor(1.0, dtype=last_depths.dtype, device=last_depths.device)
        camera_poses[:, :3, 3] = camera_poses[:, :3, 3] / Radius
        R = camera_poses[:, :3, :3]
        t = camera_poses[:, :3, 3]
        rot_vec = matrix_to_quaternion(R)
        pose_enc = torch.cat([t, rot_vec, focal], dim=1)

        # Replace NaNs/Infs to avoid downstream visualization warnings
        depth_cano = torch.nan_to_num(last_depths / Radius, nan=0.0, posinf=0.0, neginf=0.0)
        traj_3d[..., 2] = torch.nan_to_num(traj_3d[..., 2] / Radius, nan=0.0, posinf=0.0, neginf=0.0)

        syn_real = torch.tensor([1])
        metric_rel = torch.tensor([1])
        static = torch.tensor([0])
        data_dir = scene

        H_, W_ = last_rgbs.shape[-2:]
        fx = last_intrs[:, 0, 0]
        fy = last_intrs[:, 1, 1]
        w_tensor = torch.full((last_intrs.shape[0],), W_, dtype=last_intrs.dtype, device=last_intrs.device)
        h_tensor = torch.full((last_intrs.shape[0],), H_, dtype=last_intrs.dtype, device=last_intrs.device)
        fov_x = 2.0 * torch.atan(w_tensor / (2.0 * fx))
        fov_y = 2.0 * torch.atan(h_tensor / (2.0 * fy))
        cameras = torch.cat([fov_x.unsqueeze(1), fov_y.unsqueeze(1), t, rot_vec], dim=1)

        sample_N = self.track_num
        if is_static_sel is not None and traj_3d.shape[1] > self.track_num:
            static_mask = is_static_sel.bool()
            dyn_mask = ~static_mask
            dyn_ids = torch.nonzero(dyn_mask, as_tuple=False).squeeze(1).cpu().numpy()
            static_ids = torch.nonzero(static_mask, as_tuple=False).squeeze(1).cpu().numpy()
            dyn_quota = int(round(0.8 * sample_N))
            static_quota = sample_N - dyn_quota
            selected = []
            # pick dynamics
            take_dyn = min(dyn_quota, dyn_ids.size)
            if take_dyn > 0:
                dyn_sel = np.random.choice(dyn_ids, take_dyn, replace=False).astype(int).tolist()
                selected += dyn_sel
            # fill remaining with statics
            remaining = sample_N - len(selected)
            if remaining > 0 and static_ids.size > 0:
                take_static = min(max(static_quota, remaining), static_ids.size)
                static_sel = np.random.choice(static_ids, take_static, replace=False).astype(int).tolist()
                selected += static_sel
            # if still not enough (e.g. no static or dynamic), fallback to random
            if len(selected) < sample_N:
                all_ids = np.arange(traj_3d.shape[1])
                chosen_set = set(selected)
                candidates = np.array([i for i in all_ids if i not in chosen_set], dtype=int)
                if candidates.size > 0:
                    extra = np.random.choice(candidates, min(sample_N - len(selected), candidates.size), replace=False).astype(int).tolist()
                    selected += extra
            if len(selected) > 0:
                selected = np.array(selected[:sample_N], dtype=int)
                traj_3d = traj_3d[:, selected]
                vis = vis[:, selected]
        elif traj_3d.shape[1] > self.track_num:
            t_idx = np.random.choice(traj_3d.shape[1], self.track_num, replace=False).astype(int)
            traj_3d = traj_3d[:, t_idx]
            vis = vis[:, t_idx]

        tracks = torch.cat([traj_3d, vis.unsqueeze(-1).float()], dim=-1)
        N = traj_3d.shape[1]
        query_points = torch.zeros((N, 3), dtype=traj_3d.dtype, device=traj_3d.device)
        vis_bool = vis > 0
        for n in range(N):
            idxs = torch.where(vis_bool[:, n])[0]
            if idxs.numel() > 0:
                f = idxs[0]
                query_points[n, :2] = traj_3d[f, n, :2]
                query_points[n, 2] = f.to(query_points.dtype)
            else:
                query_points[n, :2] = traj_3d[0, n, :2]
                query_points[n, 2] = torch.tensor(0, dtype=query_points.dtype, device=query_points.device)

        views = dict(
            rgbs=last_rgbs,
            depths=depth_cano,
            pose_enc=pose_enc,
            traj_mat=camera_poses,
            intrs=last_intrs,
            traj_3d=traj_3d,
            vis=vis,
            syn_real=syn_real,
            metric_rel=metric_rel,
            static=static,
            data_dir=data_dir,
            cameras=cameras,
            tracks=tracks,
            query_points=query_points,
        )
        return views


if __name__ == "__main__":
    # from models.SpaTrackV2.datasets.base_sfm_dataset import view_name
    DATA_DIR = "/mnt/bn/robot-sim-hl-4d/users/longyushi/RoboTwinTracks"
    dataset = RobotWin(split="train", ROOT=DATA_DIR, resolution=518, aug_crop=16, num_views=16, track_num=200)
    rng = np.random.default_rng(seed=0)
    # 原主函数内容注释：单样本可视化
    data_ret = dataset._get_views(0, (480, 480), rng)
    viser = Visualizer(save_dir=".", grayscale=True, fps=10, pad_value=0, tracks_leave_trace=5)
    viser.visualize(video=data_ret["rgbs"][None], tracks=data_ret["traj_3d"][None, ..., :2], visibility=data_ret["vis"][None], filename="robotwin_test")
    from models.SpaTrackV2.datasets.vis3d_check import vis4d
    vis4d(
        data_ret["rgbs"],
        data_ret["depths"],
        data_ret["traj_mat"],
        data_ret["intrs"],
        track3d=data_ret["traj_3d"],
        workspace="/mnt/bn/robot-sim-hl/users/longyushi/workdir/UniTrack/viser_result/robotwin",
    )

    # # 新增：遍历全部数据，检查 query 或 track 个数是否为 0 并打印
    # total = len(dataset)
    # zero_query = []
    # zero_track = []
    # for idx in range(total):
    #     try:
    #         views = dataset._get_views(idx, (224, 224), rng)
    #     except Exception as e:
    #         print(f"[RobotWin][ERROR] idx={idx} exception={repr(e)}", flush=True)
    #         continue
    #     scene = views.get("data_dir", f"idx_{idx}")
    #     tracks = views.get("tracks", None)
    #     query_points = views.get("query_points", None)
    #     n_tracks = int(tracks.shape[1]) if isinstance(tracks, torch.Tensor) else -1
    #     n_query = int(query_points.shape[0]) if isinstance(query_points, torch.Tensor) else -1
    #     if n_query == 0:
    #         zero_query.append((idx, scene))
    #     if n_tracks == 0:
    #         zero_track.append((idx, scene))
    #     print(f"[RobotWin][CHECK] idx={idx} scene={scene} n_tracks={n_tracks} n_query={n_query}", flush=True)
    # print(f"[RobotWin][SUMMARY] total={total} zero_query_count={len(zero_query)} zero_track_count={len(zero_track)}", flush=True)
    # if zero_query:
    #     print("[RobotWin][ZERO_QUERY]", zero_query, flush=True)
    # if zero_track:
    #     print("[RobotWin][ZERO_TRACK]", zero_track, flush=True)