# Related third-party imports
from hydra.utils import instantiate, get_original_cwd

import numpy as np
import torch
import tqdm
from easydict import EasyDict as edict

from models.SpaTrackV2.metric import (
    camera_to_rel_deg, calculate_auc, calculate_auc_np, rotation_angle, translation_angle  #,camera_to_rel_deg_pair
)
from models.SpaTrackV2.train_utils import *
# from inference import run_inference
from models.SpaTrackV2.models.utils import vis_result, procrustes_analysis
from models.SpaTrackV2.metric import (
    rotation_angle, camera_to_rel_deg
)
from models.SpaTrackV2.models.utils import (
     loss_fn, pose_encoding_to_camera, AverageMeter
)
from torch.utils.checkpoint import checkpoint

from functools import partial
from models.SpaTrackV2.datasets.tartan_utils.evaluate import ATEEvaluator, RPEEvaluator
from models.SpaTrackV2.datasets.tartan_utils.eval_ate_scale import align, plot_traj
import wandb
from models.SpaTrackV2.utils.visualizer import Visualizer
from pathlib import Path

vis_track = Visualizer(grayscale=False,
                    fps=10, pad_value=50, tracks_leave_trace=0) 

eval_ate = ATEEvaluator()
eval_rpe = RPEEvaluator()

def has_nan_gradients(model):
    for param in model.parameters():
        if param.grad is not None and torch.isnan(param.grad).any():
            return True
    return False

def adjust_size(height, width, macro_block_size=16):
    """
    调整尺寸以满足宏块大小的要求。
    :param height: 原始高度
    :param width: 原始宽度
    :param macro_block_size: 宏块大小（通常是16）
    :return: 调整后的高度和宽度
    """
    new_height = (height + macro_block_size - 1) // macro_block_size * macro_block_size
    new_width = (width + macro_block_size - 1) // macro_block_size * macro_block_size
    return new_height, new_width

def vis_video_depth(video_depth: torch.tensor, output_path: str = None, 
                    frame_rate: int=60, output_width: int=518, frame_height: int=518,
                    wandb_hw: int=224):
    """
    visualize the video depth.
    video_depth: T H W
    """
    output_width, frame_height = video_depth.shape[1], video_depth.shape[0]
    filt_max = video_depth.max()
    video_depth = (video_depth - video_depth.min())/(filt_max-video_depth.min()) * 255.0
    new_height, new_width = None, None
    if output_path is None:
        vid_rgb = []
        for i in range(video_depth.shape[0]):
            depth = video_depth[i].squeeze().detach().cpu().numpy().astype(np.uint8)
            depth_color = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)
            depth_color = cv2.resize(depth_color, (wandb_hw, wandb_hw))
            depth_color = cv2.cvtColor(depth_color, cv2.COLOR_BGR2RGB)
            # adjust the size
            if new_height is None or new_width is None:
                new_height, new_width = adjust_size(depth_color.shape[0], depth_color.shape[1])
            # resize the frame
            resized_depth_color = cv2.resize(depth_color, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            vid_rgb.append(resized_depth_color)

        vid_rgb = np.stack(vid_rgb, axis=0)
        return vid_rgb
    else:
        # out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
        #                     frame_rate, (output_width, frame_height))
        video_depth_np = []
        for i in range(video_depth.shape[0]):
            depth = video_depth[i].squeeze().detach().cpu().numpy().astype(np.uint8)
            depth_color = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)
            # adjust the size
            if new_height is None or new_width is None:
                new_height, new_width = adjust_size(depth_color.shape[0], depth_color.shape[1])
            # resize the frame
            resized_depth_color = cv2.resize(depth_color, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            resized_depth_color = cv2.cvtColor(resized_depth_color, cv2.COLOR_BGR2RGB)
            video_depth_np.append(resized_depth_color)

        video_depth_np = np.stack(video_depth_np, axis=0)

        import imageio
        imageio.mimwrite(output_path, video_depth_np, fps=8)
        # out.release()
        return None

def train_fn(
    model, dataloader, cfg, optimizer, lite, scaler, 
    lr_scheduler, training=True, viz=None, epoch=-1, logger_tf=None, logger=None,
    logger_wb=None
):
    
    depth_loss = AverageMeter("depth_Loss", ":.4f")
    ab_loss = AverageMeter("abs_v_Loss", ":.4f")
    vis_loss = AverageMeter("vis_Loss", ":.4f")
    track_loss = AverageMeter("track_Loss", ":.4f")
    conf_loss = AverageMeter("conf_Loss", ":.4f")
    dyn_loss = AverageMeter("dyn_Loss", ":.4f")
    rot_err = AverageMeter("rot_error", ":.4f")
    trans_err = AverageMeter("tran_error", ":.4f")
    sync_loss = AverageMeter("sync_Loss", ":.4f")

    if training:
        model.train()
        model.base_model.to(model.device)
    for step, batch_raw in enumerate(tqdm.tqdm(dataloader, disable=not lite.is_global_zero)):
        # get the global step
        global_step = epoch * len(dataloader) + step
        
        if training:
            
            optimizer.zero_grad() 
            # move data to devices
            batch = {k: v.to(model.device) for k, v in batch_raw.items() if isinstance(v, torch.Tensor)}
            dtype = next(model.parameters()).dtype
            annots = {
                        "poses_gt": batch["pose_enc"].to(dtype), 
                        "depth_gt": batch["depths"].to(dtype), 
                        "metric": True,
                        "traj_3d": batch["traj_3d"].to(dtype),
                        "vis": batch["vis"],
                        "syn_real": batch["syn_real"],
                        "metric_rel": batch["metric_rel"],
                        "traj_mat": batch["traj_mat"].to(dtype),
                        "iters": global_step,
                        "data_dir": batch_raw["data_dir"],
                        "intrs": batch["intrs"]
                    }
            if batch["depths"].to(dtype).sum() == 0:
                annots.pop("depth_gt"), annots.pop("poses_gt"), annots.pop("traj_mat"), annots.pop("intrs")
                annots.update({"custom_vid": True})
            
            batch["rgbs"] = batch["rgbs"].to(dtype)

            with lite.autocast():
                kwargs = {"est_track": cfg.train.est_track,
                           "est_depth": cfg.train.est_depth,
                           "est_pose": cfg.train.est_pose,
                           "stage": cfg.train.stage}
                
                if cfg.train.stage != 3:
                    if hasattr(model, 'module'):
                        ret = model.module(batch["rgbs"], annots, **kwargs)
                    else:
                        ret = model(batch["rgbs"], annots, **kwargs)
                else:
                    if hasattr(model, 'module'):
                            ret = model.module.forward_stream(video = batch["rgbs"][0], window_len=cfg.model.Track_cfg.s_wind,
                                                                    overlap_len=cfg.model.Track_cfg.overlap,
                                                                    annots_train=annots, **kwargs)
                    else:
                        ret = model.forward_stream(video = batch["rgbs"][0], window_len=cfg.model.Track_cfg.s_wind,
                                                overlap_len=cfg.model.Track_cfg.overlap,
                                                annots_train=annots, **kwargs)
            
                loss = ret["loss"]
                
                # calculate the camear pose loss
                c2w_traj_est = ret["poses_pred"]
                try:
                    # _, _, est_traj_aligned = eval_ate.evaluate(c2w_traj_est[0].detach().cpu().numpy(),
                    #                                                                 batch["traj_mat"][0].cpu().numpy(), scale=True)
                                                                                                    # align the traj_mat with gt
                    est_traj_aligned = c2w_traj_est[0].clone().detach().cpu().numpy()
                    rpe_error = eval_rpe.evaluate(batch["traj_mat"][0].cpu().numpy(), est_traj_aligned)
                    traj_pts = batch["traj_mat"][0][:,:3, 3]
                    traj_pts = ((traj_pts[1:] - traj_pts[:-1]).norm(dim=-1)).sum()
                    rot_error = rpe_error[0]/np.pi*180 # degrees
                    if traj_pts.abs() < 5e-2:
                        traj_pts = 1
                    tran_error = rpe_error[1]/traj_pts*100 # percentage
                except:
                    rot_error = 0
                    tran_error = 0
                
                if "custom_vid" in annots:  
                    rot_err.update(0, batch["rgbs"].shape[0])
                    trans_err.update(0, batch["rgbs"].shape[0])
                else:
                    rot_err.update(rot_error, batch["rgbs"].shape[0])
                    trans_err.update(tran_error, batch["rgbs"].shape[0])
                
                if ret["depth_loss"] > 0:
                    depth_loss.update(ret["depth_loss"].item(), batch["rgbs"].shape[0])
                if ret["ab_loss"] > 0:
                    ab_loss.update(ret["ab_loss"].item(), batch["rgbs"].shape[0])
                if ret["vis_loss"] > 0:
                    vis_loss.update(ret["vis_loss"].item(), batch["rgbs"].shape[0])
                    conf_loss.update(ret["conf_loss"].item(), batch["rgbs"].shape[0])
                if ret["sync_loss"] > 0:
                    sync_loss.update(ret["sync_loss"].item(), batch["rgbs"].shape[0])
                if ret["dyn_loss"] > 0:
                    dyn_loss.update(ret["dyn_loss"].item(), batch["rgbs"].shape[0])
                if ret["track_loss"] > 0:
                    track_loss.update(ret["track_loss"].item(), batch["rgbs"].shape[0])
            
            lite.barrier()

            # if type(loss) == torch.Tensor:
            lite.backward(scaler.scale(loss))
            # if (loss.requires_grad)&(torch.isnan(loss).sum() == 0)&((loss>2e3).sum() == 0):
            #     lite.backward(scaler.scale(loss))
            # else:
            #     print("Warning: loss does not require gradient, skipping backward pass.")
            #     loss.detach_()  # manually detach the loss to avoid memory leak
            #     torch.cuda.empty_cache()
            #     continue
            

            scaler.unscale_(optimizer)    # unscale the gradients of optimizer's assigned params in-place


            if (cfg.train.clip_grad > 0):

                if cfg.clip_type == "norm":
                    #NOTE: clip the grad norm must be done after the unscale the optimizer
                    #NOTE: clip the grad norm by their groups
                    for group in optimizer.param_groups:
                        torch.nn.utils.clip_grad_norm_(group['params'], cfg.train.clip_grad)
                elif cfg.clip_type == "value":
                    torch.nn.utils.clip_grad_value_(model.parameters(), cfg.train.clip_grad)
            
            # print the gradient norm
            # for name, param in model.named_parameters():
            #     if param.grad is not None:
            #         print(f"the norm of gradient of {name}: {param.grad.norm()}")
            # import pdb; pdb.set_trace()

            if torch.isnan(next(p for p in model.parameters() if p.grad is not None).grad).any():
                for name, param in model.named_parameters():
                    if param.grad is not None and torch.isnan(param.grad).any():
                        print(f"NaN gradient found in parameter {name}")
                if lite.is_global_zero:
                    save_path = Path(
                        f"{cfg.exp_dir}/nan_model.pth"
                    )
                    save_dict = {
                        "model": model.module.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": lr_scheduler.state_dict(),
                        "total_steps": len(dataloader) * epoch,
                    }
                    logging.info(f"Saving file {save_path}")
                    torch.save(save_dict, save_path)
                    torch.cuda.empty_cache()

            # else:

            scaler.step(optimizer)
            lr_scheduler.step()
            scaler.update() 

            # visualize the results
            if (lite.is_global_zero)&(global_step%cfg.train.print_interval == 0):
                with torch.no_grad():
                    # log the loss and the depth info
                    logger_tf.add_scalar("train/loss", loss, global_step)
                    logger_tf.add_scalar("train/learning_rate", 
                                        lr_scheduler.get_lr()[0], global_step)
                    logger_tf.add_scalar("train/depth_loss", depth_loss.avg, global_step)
                    logger_tf.add_scalar("train/ab_loss", ab_loss.avg, global_step)
                    logger_tf.add_scalar("train/vis_loss", vis_loss.avg, global_step)
                    logger_tf.add_scalar("train/sync_loss", sync_loss.avg, global_step)
                    logger_tf.add_scalar("train/track_loss", track_loss.avg, global_step)
                    logger_tf.add_scalar("train/conf_loss", conf_loss.avg, global_step)
                    logger_tf.add_scalar("train/dyn_loss", dyn_loss.avg, global_step)
                    logger_tf.add_scalar("train/rot_error", rot_err.avg, global_step)
                    logger_tf.add_scalar("train/tran_error", trans_err.avg, global_step)
                    logger.info(f"Epoch {epoch}, Step {step}, Loss: {loss.item():.4f}, "
                                f"Depth Loss: {depth_loss.avg:.4f}, "
                                f"Abs V Loss: {ab_loss.avg:.4f}, Vis Loss: {vis_loss.avg:.4f}, " 
                                f"Sync Loss: {sync_loss.avg:.4f}, Track Loss: {track_loss.avg:.4f},"
                                f"Conf Loss: {conf_loss.avg:.4f},"
                                f"Dyn Loss: {dyn_loss.avg:.4f},"
                                f"Rot Error: {rot_err.avg:.4f},"
                                f"Trans Error: {trans_err.avg:.4f}"
                                )
                    # log with wandb
                    if logger_wb is not None:
                        logger_wb.log({
                            "train/loss": loss,
                            "train/learning_rate": lr_scheduler.get_lr()[0],
                            "train/depth_loss": depth_loss.avg,
                            "train/ab_loss": ab_loss.avg,
                            "train/vis_loss": vis_loss.avg,
                            "train/sync_loss": sync_loss.avg,
                            "train/track_loss": track_loss.avg,
                            "train/conf_loss": conf_loss.avg,
                            "train/dyn_loss": dyn_loss.avg,
                            "train/rot_error": rot_err.avg,
                            "train/tran_error": trans_err.avg,
                        }, step=global_step)

                    # reset the loss
                    depth_loss.reset()
                    ab_loss.reset()
                    vis_loss.reset()
                    sync_loss.reset()
                    track_loss.reset()
                    conf_loss.reset()
                    dyn_loss.reset()
                    rot_err.reset()
                    trans_err.reset()
            
            exception_case = (tran_error > 20) and (cfg.train.stage == 1)
            exception_case = False
            exception_name = ["norm", "abnorm"]
            if ((lite.is_global_zero)&(global_step%200 == 0))|(exception_case) and (annots.get("custom_vid", False)==False):

                with torch.no_grad():
                    # visualize the results
                    os.makedirs(f"vis_depth", exist_ok=True)
                    gt_rel_dp_vis = 1/(annots["depth_gt"][0].squeeze().float().clamp(min=1e-5))
                    # gt_rel_dp_vis = (gt_rel_dp_vis-gt_rel_dp_vis.min())/(gt_rel_dp_vis.max()-gt_rel_dp_vis.min())
                    gt_rel_dp_vis[gt_rel_dp_vis>30] = 0.0
                    gt_rel_dp_vis = gt_rel_dp_vis.clamp(min=0.0, max=20.0)
                    gt_reldepth = vis_video_depth(gt_rel_dp_vis)
                    # vis tracks
                    test_tracks = ret["rgb_tracks"][...,:3]
                    test_tracks = (test_tracks / (test_tracks[...,2:].abs()+1e-2))
                    test_tracks = torch.einsum(
                        'btik,btnk->btni',
                        ret["intrs"].cpu(),
                        test_tracks.cpu()
                    ) # B, T, N, 2
                    rgbs_vis = ret["imgs_raw"][0]
                    rgbs_vis = vis_track.visualize(video=rgbs_vis[None],
                                        tracks=test_tracks[:,:,:annots["traj_3d"][...,:2].shape[2],:2], 
                                        visibility=ret["vis_est"],
                                        save_video=False)
                    rgbs_vis = torch.nn.functional.interpolate(rgbs_vis[0],
                                                                size=(224,224),
                                                                mode="bilinear", align_corners=False).detach().cpu().numpy()
                    
                    rgbs_gt_vis = vis_track.visualize(video=ret["imgs_raw"][0][None],
                                        tracks=ret["traj_est"][...,:2],
                                        visibility=ret["vis_est"],
                                        save_video=False)
                    rgbs_gt_vis = torch.nn.functional.interpolate(rgbs_gt_vis[0],
                                                                  size=(224,224),
                                                                  mode="bilinear", align_corners=False).detach().cpu().numpy()
                    
                    if logger_wb is not None:
                        logger_wb.log({
                                f"gt_relvideo_{exception_name[int(exception_case)]}": wandb.Video(gt_reldepth.transpose(0,3,1,2), fps=4, caption="Training Progress"),
                            }, step=global_step)    
                        logger_wb.log({
                                f"tracks_{exception_name[int(exception_case)]}": wandb.Video(rgbs_vis, fps=4, caption="Training Progress"),
                            }, step=global_step)
                        logger_wb.log({
                                f"gt_tracks_{exception_name[int(exception_case)]}": wandb.Video(rgbs_gt_vis, fps=4, caption="Training Progress"),
                            }, step=global_step)
                        # logger_wb.log({
                        #         "dyn_prob": wandb.Video(dyn_prob_vis, fps=4, caption="Training Progress"),
                        #     }, step=global_step)
                    if logger_tf is not None:
                        logger_tf.add_video(f"train/gt_relvideo_{exception_name[int(exception_case)]}", gt_reldepth.transpose(0,3,1,2)[None], global_step)
                        logger_tf.add_video(f"train/tracks_{exception_name[int(exception_case)]}", rgbs_vis[None], global_step)
                        logger_tf.add_video(f"train/gt_tracks_{exception_name[int(exception_case)]}", rgbs_gt_vis[None], global_step)
                        # logger_tf.add_video("train/dyn_prob", dyn_prob_vis[None], global_step)
                    
                    if ((cfg.train.save_4d)&(global_step%200 == 0))|(exception_case):   
                        viser4d_dir = os.path.join(cfg.exp_dir,f"viser_4d_{global_step}_{exception_name[int(exception_case)]}")
                        os.makedirs(viser4d_dir, exist_ok=True)
                        # save the 4d results
                        # depth_est = ret["depth"]
                        depth_est = annots["depth_gt"][0]
                        unc_metric = ret["unc_metric"]
                        mask = (unc_metric>0.5).squeeze(1)
                        if cfg.train.stage == 1:
                            pose_est =  annots["traj_mat"][0] # ret["c2w_traj"].squeeze(0)
                        else:
                            pose_est = ret["poses_pred"].squeeze(0)
                        rgb_tracks = ret["rgb_tracks"].squeeze(0)
                        dyn_preds = ret["dyn_preds"].squeeze(0)
                        rgb_tracks = rgb_tracks # B, T, N, 2
                        intrinsics = ret["intrs"].squeeze(0)
                        for i in range(ret["points_map"].shape[0]):
                            img_i = ret["imgs_raw"][0][i].permute(1,2,0).cpu().numpy()
                            img_i = cv2.cvtColor(img_i, cv2.COLOR_BGR2RGB)
                            cv2.imwrite(osp.join(viser4d_dir, f'frame_{i:04d}.png'), img_i)
                            point_map = ret["points_map"][i].cpu().numpy()
                            np.save(osp.join(viser4d_dir, f'point_{i:04d}.npy'), point_map)

                        # save the json for data dir
                        data_dir = batch_raw["data_dir"]
                        with open(os.path.join(viser4d_dir, f'data_dir.json'), 'w') as f:
                            json.dump(data_dir, f)
                        np.save(os.path.join(viser4d_dir, f'intrinsics.npy'), intrinsics.cpu().numpy())
                        np.save(os.path.join(viser4d_dir, f'extrinsics.npy'), pose_est.cpu().numpy())  
                        np.save(os.path.join(viser4d_dir, f'conf.npy'), mask.float().cpu().numpy())   
                        np.save(os.path.join(viser4d_dir, f'colored_track3d.npy'), rgb_tracks.cpu().numpy()) 
                        # vis_track.visualize(video=rgbs_vis[None],
                        #                 tracks=ret["final_tracks"][...,:2], 
                        #                 visibility=ret["vis_est"],
                        #                 save_video=True)  
                        # import pdb; pdb.set_trace()

    return True

def eval_fn(
    model, dataloader, cfg, optimizer, lite, scaler, 
    lr_scheduler, training=True, viz=None, epoch=-1, logger_tf=None, logger=None,
    logger_wb=None
):

    model.eval()
    # model = model.float()

    # define the metrics
    ATE = AverageMeter("ATE", ":.4f")
    RPE0 = AverageMeter("Relative Rot error", ":.4f")
    RPE1 = AverageMeter("Relative Trans error", ":.4f")
    DMSE = AverageMeter("depth_loss", ":.4f")
    FDE = AverageMeter("focal_loss", ":.4f")
    
    # calculate the metrics
    if lite.is_global_zero:
        for step, batch in enumerate(tqdm.tqdm(dataloader, disable=not lite.is_global_zero)):
            batch = {k: v.to(model.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            annots = {
                        "poses_gt": batch["pose_enc"].float(), 
                        "depth_gt": batch["depths"].float(), 
                        "traj_mat": batch["traj_mat"].float(),
                        "metric": True
                    }
            batch["rgbs"] = batch["rgbs"].to(torch.bfloat16)
            with torch.no_grad():
                ret = model(batch["rgbs"])
                pred_SEs = ret["poses_pred"][0]
                pred_focal = ret["focal"]
                gt_SEs = annots["traj_mat"][0]
                # ate loss
                pred_SEs_r = pred_SEs
                error, gt_traj, est_traj_aligned = eval_ate.evaluate(gt_SEs.float().cpu().numpy(),
                                                                pred_SEs_r.float().cpu().numpy(), scale=True)
                # rpe loss
                rpe_error = eval_rpe.evaluate(gt_SEs.float().cpu().numpy(),
                                                                 est_traj_aligned)
                # focal loss
                H, W = batch["rgbs"].shape[-2:]
                focal_loss = torch.nn.functional.l1_loss(pred_focal,
                                                        annots["poses_gt"][:,:,-1])*H
                # depth loss
                depth_loss = torch.nn.functional.l1_loss(ret["inv_depth"].squeeze(), 
                                                        annots["depth_gt"].squeeze())
                # calculate the metrics
                ATE.update(error, batch["rgbs"].shape[0])
                RPE0.update(rpe_error[0]/np.pi*180, batch["rgbs"].shape[0])
                RPE1.update(rpe_error[1], batch["rgbs"].shape[0])
                FDE.update(focal_loss, batch["rgbs"].shape[0])
                DMSE.update(depth_loss, batch["rgbs"].shape[0])
                            
        logger.info(f"Epoch {epoch}, ATE: {ATE.avg:.4f} mm, RPE0: {RPE0.avg:.4f} degrees, RPE1: {RPE1.avg:.4f} mm, FDE: {FDE.avg:.4f} pix, DMSE: {DMSE.avg:.4f}")
        logger_tf.add_scalar("eval/ATE", ATE.avg, epoch)
        logger_tf.add_scalar("eval/RPE0", RPE0.avg, epoch)
        logger_tf.add_scalar("eval/RPE1", RPE1.avg, epoch)
        logger_tf.add_scalar("eval/FDE", FDE.avg, epoch)
        logger_tf.add_scalar("eval/DMSE", DMSE.avg, epoch)

        if logger_wb is not None:
            # log with wandb
            logger_wb.log({
                "eval/ATE": ATE.avg,
                "eval/RPE0": RPE0.avg,
                "eval/RPE1": RPE1.avg,
                "eval/FDE": FDE.avg,
                "eval/DMSE": DMSE.avg,
            }, step=epoch)

    return True