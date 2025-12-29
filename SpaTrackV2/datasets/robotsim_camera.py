import os
import os.path as osp
import glob
import numpy as np
import torch
import cv2

from models.SpaTrackV2.datasets.base_sfm_dataset import BaseSfMViewDataset
from models.SpaTrackV2.datasets.dataset_util import imread_cv2, resize_crop_video
from models.SpaTrackV2.models.utils import matrix_to_quaternion


class RobotSimCamera(BaseSfMViewDataset):
    def __init__(self, *args, ROOT, **kwargs):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.scene_list = [self.ROOT]

    def __len__(self):
        return len(self.scene_list)

    def _get_views(self, idx, resolution, rng):
        root = self.scene_list[idx]
        rgb_dir = osp.join(root, "rgb")
        depth_dir = osp.join(root, "depth")
        params = dict(np.load(osp.join(root, "camera_params.npz"), allow_pickle=True))
        frames = params["frame"].astype(np.int32)
        fx = params["fx"].astype(np.float32)
        fy = params["fy"].astype(np.float32)
        cx = params["cx"].astype(np.float32)
        cy = params["cy"].astype(np.float32)
        position = params["position"].astype(np.float32)
        rotation = params["rotation"].astype(np.float32)

        verts_npz = dict(np.load(osp.join(root, "vertices.npz"), allow_pickle=True))
        verts_frames = verts_npz["frame"].astype(np.int32)
        points_obj = verts_npz["points"]

        n_total = len(frames)
        idxs = np.linspace(0, n_total - 1, self.num_views).astype(np.int32)

        rgbs = []
        depths_m = []
        intrs = []
        extrs_c2w = []

        for i in idxs:
            fn = f"frame_{int(frames[i]):04d}.png"
            rgb_path = osp.join(rgb_dir, fn)
            depth_path = osp.join(depth_dir, fn)

            rgb = imread_cv2(rgb_path)
            depth_u16 = imread_cv2(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
            depth_m = depth_u16 / 1000.0

            K = np.zeros((3, 3), dtype=np.float32)
            K[0, 0] = fx[i]
            K[1, 1] = fy[i]
            K[0, 2] = cx[i]
            K[1, 2] = cy[i]
            K[2, 2] = 1.0

            R_wc = rotation[i]
            t_wc = position[i]
            T_c2w = np.eye(4, dtype=np.float32)
            T_c2w[:3, :3] = R_wc
            T_c2w[:3, 3] = t_wc

            rgbs.append(rgb)
            depths_m.append(depth_m)
            intrs.append(K)
            extrs_c2w.append(T_c2w)

        rgbs = np.stack(rgbs, axis=0)
        depths_m = np.stack(depths_m, axis=0)
        intrs = np.stack(intrs, axis=0)
        extrs_c2w = np.stack(extrs_c2w, axis=0)
        # Build traj_3d from vertices directly, then pass into resize_crop_video for adjustment
        first = np.array(points_obj[idxs[0]], dtype=np.float32)
        M = int(first.shape[0])
        uvd_list = []
        vis_list = []
        for i in idxs:
            arr = np.array(points_obj[i], dtype=np.float32)
            uvd_list.append(arr[:, [4, 5, 6]])
            vis_list.append(arr[:, 3] > 0.5)
        traj_3d_np = np.stack(uvd_list, axis=0)  # [T,M,3]
        vis_np = np.stack(vis_list, axis=0)      # [T,M]

        # Apply crop/resize to images, depths, intrinsics, and adjust traj_3d accordingly
        traj_3d_t = torch.from_numpy(traj_3d_np).float()
        rgbs, depths_m, Intrs, traj_3d = resize_crop_video(rgbs, depths_m, intrs, resolution[0], traj_3d=traj_3d_t)

        H_, W_ = rgbs.shape[-2:]
        u = traj_3d[..., 0]
        v = traj_3d[..., 1]
        z = traj_3d[..., 2]
        in_scope = (u > 0) & (u < W_) & (v > 0) & (v < H_) & (z > 0)
        vis = torch.from_numpy(vis_np).bool() & in_scope

        mask_vis_any = vis.sum(dim=0) > 0
        candidates = torch.where(mask_vis_any)[0].cpu().numpy()
        if candidates.size == 0:
            candidates = np.arange(M)

        N = self.track_num
        if candidates.size >= N:
            step = max(candidates.size // N, 1)
            sample_idx = candidates[::step][:N]
        else:
            sample_idx = candidates

        traj_3d = traj_3d[:, sample_idx]
        vis = vis[:, sample_idx]

        if traj_3d.shape[1] < N:
            pad = N - traj_3d.shape[1]
            traj_3d = torch.cat([traj_3d, torch.zeros(self.num_views, pad, 3)], dim=1)
            vis = torch.cat([vis, torch.zeros(self.num_views, pad, dtype=torch.bool)], dim=1)

        # Optional camera encoding similar to PointOdy
        camera_poses_c2w = torch.from_numpy(extrs_c2w).float()
        focal0 = Intrs[:, 0, 0].float() / resolution[0]
        focal1 = Intrs[:, 1, 1].float() / resolution[0]
        focal = (focal0.unsqueeze(1) + focal1.unsqueeze(1)) / 2
        R = camera_poses_c2w[:, :3, :3]
        t = camera_poses_c2w[:, :3, 3]
        rot_vec = matrix_to_quaternion(R)
        fx_t = Intrs[:, 0, 0].float()
        fy_t = Intrs[:, 1, 1].float()
        w_tensor = torch.full((Intrs.shape[0],), W_, dtype=torch.float32, device=fx_t.device)
        h_tensor = torch.full((Intrs.shape[0],), H_, dtype=torch.float32, device=fx_t.device)
        fov_x = 2.0 * torch.atan(w_tensor / (2.0 * fx_t))
        fov_y = 2.0 * torch.atan(h_tensor / (2.0 * fy_t))
        cameras = torch.cat([fov_x.unsqueeze(1), fov_y.unsqueeze(1), t, rot_vec], dim=1)

        N_final = traj_3d.shape[1]
        query_points = torch.zeros((N_final, 3), dtype=torch.float32)
        for n in range(N_final):
            idxs_vis = torch.where(vis[:, n])[0]
            f = int(idxs_vis[0].item()) if idxs_vis.numel() > 0 else 0
            query_points[n, :2] = traj_3d[f, n, :2]
            query_points[n, 2] = float(f)

        rgbs_t3hw = rgbs.contiguous()
        Intrs_t = Intrs.float()

        views = dict(
            rgbs=rgbs_t3hw,
            depths=depths_m,
            intrs=Intrs_t,
            traj_mat=torch.from_numpy(extrs_c2w).float(),
            traj_3d=traj_3d,
            vis=vis,
            cameras=cameras,
            query_points=query_points,
        )

        return views

if __name__ == "__main__":
    import numpy as np
    DATA_DIR = "/mnt/bn/robot-sim-hl-4d/public-data/robot_sim_data/camera_0"
    dataset = RobotSimCamera(split='train', ROOT=DATA_DIR, resolution=224, aug_crop=16, num_views=64, track_num=200)
    rng = np.random.default_rng(seed=0)
    data_ret = dataset._get_views(0, (518, 518), rng)
    try:
        from models.SpaTrackV2.utils.visualizer import Visualizer
        viser = Visualizer(save_dir=".", grayscale=False, fps=10, pad_value=0, tracks_leave_trace=5)
        viser.visualize(video=data_ret["rgbs"][None], tracks=data_ret["traj_3d"][None, ..., :2], visibility=data_ret["vis"][None], filename="robotsim_test")
    except Exception:
        pass
    from models.SpaTrackV2.datasets.vis3d_check import vis4d
    vis4d(data_ret["rgbs"], data_ret["depths"], data_ret["traj_mat"], data_ret["intrs"], track3d=data_ret["traj_3d"], workspace="/mnt/bn/robot-sim-hl/users/longyushi/workdir/UniTrack/viser_result/robotsim")
