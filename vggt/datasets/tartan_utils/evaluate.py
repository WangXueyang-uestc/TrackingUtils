# Copyright (c) 2020 Carnegie Mellon University, Wenshan Wang <wenshanw@andrew.cmu.edu>
# For License information please see the LICENSE file in the root directory.

import numpy as np
from models.SpaTrackV2.datasets.tartan_utils.traj_tf import trajectory_transform, rescale
from models.SpaTrackV2.datasets.tartan_utils.cam_tf import pos_quats2SE_matrices, SE2pos_quat
from models.SpaTrackV2.datasets.tartan_utils.eval_rpe import evaluate_trajectory
from models.SpaTrackV2.datasets.tartan_utils.eval_ate_scale import align, plot_traj

np.set_printoptions(suppress=True, precision=2, threshold=100000)

def transform_trajs(gt_traj, est_traj, cal_scale):
    gt_traj, est_traj = trajectory_transform(gt_traj, est_traj)
    if cal_scale :
        est_traj, s = rescale(gt_traj, est_traj)
        print('  Scale, {}'.format(s))
    else:
        s = 1.0
    return gt_traj, est_traj, s

def quats2SEs(gt_traj, est_traj):
    gt_SEs = pos_quats2SE_matrices(gt_traj)
    est_SEs = pos_quats2SE_matrices(est_traj)
    return gt_SEs, est_SEs


class ATEEvaluator(object):
    def __init__(self):
        super(ATEEvaluator, self).__init__()


    def evaluate(self, gt_traj, est_traj, scale, traj_to_align=None):
        """
        est_traj: T x 3 x 4
        gt_traj: T x 3 x 4
        """

        gt_xyz = np.matrix(gt_traj[:, :3, 3].transpose())
        est_xyz = np.matrix(est_traj[:, :3, 3].transpose())
        # if the gt_xyz is too small, set the scale to 1
        if np.linalg.norm(gt_xyz, axis=0).max() < 1e-2:
            rot, trans, trans_error, s = align(gt_xyz, est_xyz, False)
        else:   
            rot, trans, trans_error, s = align(gt_xyz, est_xyz, scale)
        
        # print(' ATE scale: {}'.format(s))
        error = np.sqrt(np.dot(trans_error,trans_error) / len(trans_error))

        # align two trajs 
        if traj_to_align is not None:
            est_SEs = traj_to_align
        else:
            est_SEs = est_traj
        T = np.eye(4) 
        T[:3,:3] = rot
        T[:3,3:] = trans 
        T = np.linalg.inv(T)
        est_traj_aligned = []
        for se in est_SEs:
            se[:3,3] = se[:3,3] * s
            se_new = T.dot(se)
            est_traj_aligned.append(se_new)
        est_traj_aligned = np.stack(est_traj_aligned, axis=0)

        return error, gt_traj, est_traj_aligned

class RPEEvaluator(object):
    def __init__(self):
        super(RPEEvaluator, self).__init__()


    def evaluate(self, gt_SEs, est_SEs):

        result = evaluate_trajectory(gt_SEs.astype(np.double),
                                      est_SEs.astype(np.double))
        trans_error = np.array(result)[:,2]
        rot_error = np.array(result)[:,3]

        trans_error_mean = np.mean(trans_error)
        rot_error_mean = np.mean(rot_error)

        return (rot_error_mean, trans_error_mean)
