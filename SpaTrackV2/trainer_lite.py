# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Standard library imports

import os
import pycolmap
from hydra.core.hydra_config import HydraConfig
from collections import OrderedDict
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Union
from torch.cuda.amp import GradScaler

# Related third-party imports
from hydra.utils import instantiate, get_original_cwd
from lightning_fabric import Fabric as LightningLite
from lightning_fabric.strategies import DDPStrategy
from datetime import timedelta

import sys
import subprocess
import hydra
import models
import numpy as np
import psutil
import torch
import tqdm
import visdom
from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf, DictConfig
from models.SpaTrackV2.datasets import get_data_loader

# from test_category import test_co3d, test_imc
from models.SpaTrackV2.train_utils import *
from models.SpaTrackV2.train_eval_func import train_fn, eval_fn
# from config.vidcam_cfg import model_configs
from models.SpaTrackV2.models.SpaTrack import SpaTrack2
import torch.distributed as dist
import wandb
import threading
from models.SpaTrackV2.train_utils import find_last_checkpoint

# if oss is enabled, setup the oss bucket
if os.environ.get("OSS_AK",None) is not None:
    oss_bucket = oss_setup()
else:
    oss_bucket = None

def get_thread_count(var_name):
    return os.environ.get(var_name)

def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Lite(LightningLite):

    def get_logger(self, cfg):
        print("============ building the logger ==========")
        # get the logger
        if self.is_global_zero:

            # cleaning previous handlers
            handlers = logging.root.handlers[:]
            for handler in handlers:
                logging.root.removeHandler(handler)
            
            # set the logging 
            if os.access(os.path.join(cfg.exp_dir,'train.log'), os.W_OK):
                print(f"Directory {os.path.join(cfg.exp_dir,'train.log')} is writable.")
            else:
                print(f"Directory {os.path.join(cfg.exp_dir,'train.log')} is not writable.")

            logging.basicConfig(level=logging.INFO,
                format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                handlers=[
                logging.StreamHandler(), 
                logging.FileHandler(os.path.join(cfg.exp_dir,'train.log')) 
            ])
            logger = logging.getLogger('pytorch_training')
            logger.info(f"1. Training logs are at {os.path.join(cfg.exp_dir,'train.log')}")
            
            logger_tf = SummaryWriter(log_dir=os.path.join(cfg.exp_dir,"tb_logs"))
            logger.info(f"2. Tensorboard logs are at {os.path.join(cfg.exp_dir,'tb_logs')}")

            # get the wandb logger
            if cfg.wandb.enable:
                try:
                    wandb.login(key=cfg.wandb.key_id)
                    logger_wb = wandb.init(
                        project=cfg.wandb.project,
                        name=cfg.wandb.run_name,
                        config={
                            "learning_rate": cfg.train.lr,
                            "epochs": cfg.train.epochs,
                        },
                        )
                except Exception as e:
                    logger.info(f"Failed to login to wandb: {e}")
                    logger_wb = None
            else:
                logger_wb = None

        else:
            logger_tf, logger, logger_wb = None, None, None

        return None, logger_tf, logger, logger_wb
    
    def run(self, cfg: DictConfig, dataset=None, eval_dataset=None):
        # cfg.train.restart_num *= cfg.dist_train.num_nodes
        if self.is_global_zero:
            exp_dir_all = os.path.join(cfg.save_dir, cfg.exp_name)
            #NOTE: whether to clean the buffered experiment data
            if cfg.clean_exp:
                sub_dir_clean = os.listdir(exp_dir_all)
                sub_dir_clean = [os.path.join(exp_dir_all, sub_dir) 
                                 for sub_dir in sub_dir_clean if
                                 ("core_code" not in sub_dir)&(sub_dir not in cfg.exp_dir)]
                try:
                    print(f"======= clean the experiment directory {exp_dir_all} ===========")
                    sub_dir_clean = " ".join(sub_dir_clean)
                    os.system(f"rm -rf {sub_dir_clean}")
                except Exception as e:
                    print(f"Error: {e}")
            #NOTE: backup the code to the experiment directory for reproducibility
            exp_core_dir = os.path.join(cfg.save_dir, cfg.exp_name, "core_code")
            curr_dir = hydra.utils.get_original_cwd()
            os.makedirs(exp_core_dir, exist_ok=True)
            if (len(os.listdir(exp_core_dir)) == 0):
                print(f"======= backup the models code to {exp_core_dir} ===========")
                try:
                    os.system(
                            f"cp -r {curr_dir}/models {exp_core_dir} "
                            f"&& cp -r {curr_dir}/config {exp_core_dir} "
                            f"&& cp -r {curr_dir}/scripts {exp_core_dir} "
                            f"&& cp -r {curr_dir}/*.py {exp_core_dir}"
                            )
                except Exception as e:
                    print(f"Error: {e}")

        viz, logger_tf, logger, logger_wb = self.get_logger(cfg)

        seed_everything(cfg.seed)

        # Building datasets
        cfg.train.world_size = self.world_size
        dataloader = get_data_loader(cfg.train_dataset,
                                    cfg.batch_size, self, num_workers=cfg.train.num_workers,
                                    shuffle=True, drop_last=True, pin_mem=True)
        eval_dataloader = get_data_loader(cfg.eval_dataset,
                                1, self, num_workers=cfg.train.num_workers,
                                shuffle=False, drop_last=False, pin_mem=True)        
    
        # Instantiate the model
        model = SpaTrack2(loggers=[ viz, logger_tf, logger, logger_wb],**cfg.model)
        model.make_paras_trainable()

        num_epochs = cfg.train.epochs

        # Building optimizer
        optimizer, lr_scheduler = build_optimizer(cfg, model, dataloader)
        
        scaler = GradScaler(enabled=(cfg.mixed_precision in ['bf16-mixed','16-mixed'] ))
        
        start_epoch = 0
        
        ########################################################################
        print(f"This is the pretrained ckpt:{cfg.train.resume_ckpt}")
        if cfg.train.resume_ckpt:
            last_checkpoint = cfg.train.resume_ckpt
            try:
                resume_epoch = int(os.path.basename(last_checkpoint)[-10:-4])
            except:
                resume_epoch = -1

            if last_checkpoint is not None:
                print(f"========== [Rank {torch.distributed.get_rank()}] Loading ckpt from {last_checkpoint} ==========")
                state_dict = torch.load(last_checkpoint, map_location="cpu")
                if "model" in state_dict:
                    model_dict = model.state_dict()
                    filtered_dict = {k: v for k, v in state_dict["model"].items() 
                                   if k in model_dict and model_dict[k].shape == v.shape}
                    model.load_state_dict(filtered_dict, strict=(cfg.relax_load==False))
                    print(f"Loaded {len(filtered_dict)}/{len(state_dict['model'])} parameters with matched shapes")
                else:
                    # filter the shape mismatch
                    model_dict = model.state_dict()
                    filtered_dict = {k: v for k, v in state_dict.items() 
                                   if k in model_dict and model_dict[k].shape == v.shape}
                    model.load_state_dict(filtered_dict, strict=(cfg.relax_load==False))
                    print(f"Loaded {len(filtered_dict)}/{len(state_dict)} parameters with matched shapes")
                # optimizer.load_state_dict(state_dict["optimizer"])
                # lr_scheduler.load_state_dict(state_dict["scheduler"])
                start_epoch = 0

            else:
                print(f"Starting from scratch and last checkpoint is {last_checkpoint}")
        ########################################################################
        if self.is_global_zero:
            print("length of train dataloader is: ", len(dataloader))
            print("length of eval dataloader is: ", len(eval_dataloader))
            print(f"dataloader has {dataloader.num_workers} num_workers")

        # CHECKPOINT RESUMING
        if cfg.train.auto_resume:

            last_checkpoint = find_last_checkpoint(cfg.exp_dir)

            try:
                resume_epoch = int(os.path.basename(last_checkpoint)[-10:-4])
            except:
                resume_epoch = -1

            if last_checkpoint is not None and resume_epoch > 0:
                print(f"========== [Rank {torch.distributed.get_rank()}] Loading ckpt from {last_checkpoint} ==========")
                state_dict = torch.load(last_checkpoint, map_location="cpu")
                optimizer.load_state_dict(state_dict["optimizer"])
                model.load_state_dict(state_dict["model"], strict=False)
                lr_scheduler.load_state_dict(state_dict["scheduler"])
                start_epoch = resume_epoch
      


        print(f"[Rank {torch.distributed.get_rank()}] ========== Synchronizing all processes ==========", flush=True)
        print(f"[Rank {torch.distributed.get_rank()}] torch.distributed.is_initialized(): {torch.distributed.is_initialized()}", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        self.barrier("sync_optimizers")
        
        # preparation
        model, optimizer = self.setup(model, optimizer, move_to_device=True)
        
        # move the optimizer to cuda
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(model.device)

        for epoch in range(start_epoch, num_epochs):
            seed_everything(cfg.seed + epoch * 1000)
            
            if hasattr(dataloader, 'dataset') and hasattr(dataloader.dataset, 'set_epoch'):
                dataloader.dataset.set_epoch(cfg.train.epochs)
            if hasattr(dataloader, 'sampler') and hasattr(dataloader.sampler, 'set_epoch'):
                dataloader.sampler.set_epoch(cfg.train.epochs)
            if hasattr(eval_dataloader, 'dataset') and hasattr(eval_dataloader.dataset, 'set_epoch'):
                eval_dataloader.dataset.set_epoch(cfg.train.epochs)
            if hasattr(eval_dataloader, 'sampler') and hasattr(eval_dataloader.sampler, 'set_epoch'):
                eval_dataloader.sampler.set_epoch(cfg.train.epochs)

            if (epoch != start_epoch) and epoch % cfg.train.ckpt_interval == 0:
                
                ckpt_path = os.path.join(cfg.exp_dir, f"ckpt_{epoch:06}")
                print(f"----------Saving the ckpt at epoch {epoch} to {ckpt_path}----------")

                if self.is_global_zero:
                    ckpt_iter = "0" * (6 - len(str(epoch))) + str(
                                epoch
                            )
                    save_path = Path(
                        f"{cfg.exp_dir}/ckpt_epoch{ckpt_iter}.pth"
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
                    # upload_directory(save_dir, oss_bucket, args.log_dir)
                    if oss_bucket is not None:
                        log_dir = os.environ.get("EXP_PATH", None)
                        threading.Thread(target=partial(upload_directory,
                                                            cfg.exp_dir, oss_bucket, log_dir)).start()

            # if (epoch != 0) and (epoch % cfg.train.eval_interval == 0):
            #     print(f"----------Start to eval at epoch {epoch}----------")
            #     eval_fn(
            #         model, eval_dataloader, cfg, optimizer, self, scaler,
            #         lr_scheduler, training=False, epoch=epoch,
            #         logger_tf=logger_tf, viz=viz, logger=logger, logger_wb=logger_wb
            #     )  # viz=viz)
            # else:
            #     print(f"----------Skip the test/eval at epoch {epoch}----------")

            # Training

            print(f"----------Start to train at epoch {epoch}----------")
            train_fn(
                model, dataloader, cfg, optimizer, self, scaler,
                lr_scheduler, training=True, epoch=epoch, logger_tf=logger_tf,
                viz=viz, logger=logger, logger_wb=logger_wb
            ) 

            print(f"----------Finish the train at epoch {epoch}----------")

            if self.is_global_zero:
                lr = lr_scheduler.get_last_lr()[0]
                print(f"----------LR is {lr}----------")
    
        if self.is_global_zero:
            # save the final model
            print(f"=========== Saving the final model to {cfg.exp_dir} ===============")
            save_path = Path(f"{cfg.exp_dir}/final_model.pth")
            torch.save(model.module.state_dict(), save_path)
        # terminate the wandb
        if logger_wb is not None:
            logger_wb.finish()
        return True
    

def run(cfg: DictConfig):

    OmegaConf.set_struct(cfg, False)
    # get the Master IP and RANK
    MASTER_IP = os.environ.get("MASTER_IP", "127.0.0.1") 
    NODE_RANK = os.environ.get("NODE_RANK", "0")
    # torch.set_float32_matmul_precision('highest')
    # torch.distributed.init_process_group(backend="gloo")
    strategy_ = DDPStrategy(find_unused_parameters=True,
                                            static_graph=True)
    strategy_._timeout = timedelta(days=1)
    trainer = Lite(
        strategy=strategy_,
        devices="auto",
        accelerator="gpu",
        precision=cfg.mixed_precision,   # will save much gpu memory 
        num_nodes=cfg.dist_train.num_nodes,
    )

    trainer.run(cfg)
