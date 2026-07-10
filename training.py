from __future__ import annotations

import os
import time
from copy import deepcopy
from functools import partial

import h5py
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.pan_dataset import PanDataset
from diffusion.diffusion_ddpm_pan import GaussianDiffusion, make_beta_schedule
from models.srino import KENet, M2PNet, SRINO, SRINOBase, apply_blur_kernel
from utils.logger import TensorboardLogger
from utils.misc import model_load, resolve_checkpoint_path, seed_everything, seed_worker
from utils.optim_utils import EmaUpdater
from utils.visualization import gray_tensor_to_uint8, rgb_tensor_to_uint8, to_unit_range


def _make_logger(cfg, comment):
    stf_time = time.strftime("%m-%d_%H-%M", time.localtime())
    return TensorboardLogger(
        cfg.tensorboard_dir,
        os.path.join(cfg.log_dir, f"{stf_time}-{comment}.log"),
    )


def _make_dataset_loaders(cfg, dataset_name):
    train_generator = torch.Generator()
    train_generator.manual_seed(cfg.seed)
    valid_generator = torch.Generator()
    valid_generator.manual_seed(cfg.seed + 1)
    dataset_used = partial(
        PanDataset,
        full_res=False,
        data_range=cfg.data_range,
        division=cfg.division_dict[dataset_name],
        channels=cfg.image_n_channel_dict[dataset_name],
    )
    with h5py.File(cfg.train_dataset_path, "r") as d_train:
        ds_train = dataset_used(d_train)
    with h5py.File(cfg.valid_dataset_path, "r") as d_valid:
        ds_valid = dataset_used(d_valid)
    dl_train = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=cfg.num_workers,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=train_generator,
    )
    dl_valid = DataLoader(
        ds_valid,
        batch_size=cfg.valid_batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=cfg.num_workers,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=valid_generator,
    )
    return dl_train, dl_valid


def _make_diffusion(cfg, denoise_fn, channels, loss_type):
    diffusion = GaussianDiffusion(
        denoise_fn,
        channels=channels,
        loss_type=loss_type,
        self_condition_prob=cfg.self_condition_prob,
    )
    schedule = cfg.schedule_type if cfg.schedule_type else "cosine"
    diffusion.set_new_noise_schedule(make_beta_schedule(schedule, cfg.n_steps, cosine_s=8e-3))
    return diffusion.to(cfg.device)


def _make_scheduler(cfg, optimizer):
    return torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg.scheduler_milestones,
        gamma=cfg.scheduler_gamma,
    )


def _save_validation_images(cfg, dataset_name, stage, iteration, sr, gt, lms, pan, image_labels=None):
    if not cfg.train_visualization_enabled:
        return
    if image_labels is None:
        image_labels = {
            "sr": "sr",
            "gt": "gt",
            "lms": "lms",
            "pan": "pan",
            "error": "error_map",
        }
    rgb_channels = cfg.rgb_channel[dataset_name]
    save_dir = os.path.join(cfg.visual_dir, "train", stage, f"iter_{iteration}")
    os.makedirs(save_dir, exist_ok=True)
    n = min(sr.shape[0], cfg.train_visualization_max_images)
    for idx in range(n):
        Image.fromarray(rgb_tensor_to_uint8(sr[idx], rgb_channels, cfg.data_range)).save(
            os.path.join(save_dir, f"{idx:03d}_{image_labels['sr']}.png")
        )
        Image.fromarray(rgb_tensor_to_uint8(gt[idx], rgb_channels, cfg.data_range)).save(
            os.path.join(save_dir, f"{idx:03d}_{image_labels['gt']}.png")
        )
        Image.fromarray(rgb_tensor_to_uint8(lms[idx], rgb_channels, cfg.data_range)).save(
            os.path.join(save_dir, f"{idx:03d}_{image_labels['lms']}.png")
        )
        Image.fromarray(gray_tensor_to_uint8(pan[idx], cfg.data_range)).save(
            os.path.join(save_dir, f"{idx:03d}_{image_labels['pan']}.png")
        )
        err = (to_unit_range(sr[idx], cfg.data_range) - to_unit_range(gt[idx], cfg.data_range)).abs().mean(dim=0)
        Image.fromarray(gray_tensor_to_uint8(err, cfg.data_range, normalized=False)).save(
            os.path.join(save_dir, f"{idx:03d}_{image_labels['error']}.png")
        )


def _common_info(cfg, logger, dataset_name):
    logger.print(f"run dir: {cfg.run_dir}")
    logger.print(f"dataset name: {dataset_name}")
    logger.print(f"dataset norm division: {cfg.division_dict[dataset_name]}")
    logger.print(f"dataset data range: {cfg.data_range}")
    logger.print(f"rgb channel: {cfg.rgb_channel[dataset_name]}")


def _save_checkpoint(state_dict, latest_path, iter_path, logger, stage_name, iteration):
    os.makedirs(os.path.dirname(latest_path), exist_ok=True)
    torch.save(state_dict, latest_path)
    torch.save(state_dict, iter_path)
    logger.print(f"[checkpoint] {stage_name} saved at iteration {iteration}: {latest_path}")


def _resolve_pretrained_for_stage2(cfg, logger, dataset_name):
    ckpt_specs = {
        "stage1": "pretrained_stage1",
        "kenet": "pretrained_kenet",
        "m2p": "pretrained_m2p",
    }
    for stage, cfg_name in ckpt_specs.items():
        path = resolve_checkpoint_path(
            getattr(cfg, cfg_name),
            cfg.output_root,
            cfg.project_name,
            stage,
            dataset_name,
        )
        setattr(cfg, cfg_name, path)
        logger.print(f"[checkpoint] Resolved {cfg_name}: {path}")


def _diffusion_condition(stage, hr, lms, pan):
    return {"gt": hr} if stage == "stage1" else {"lms": lms, "pan": pan}


def _validate_diffusion_stage(cfg, stage, diffusion, dl_valid, data_range_width):
    diffusion.eval()
    valid_l1_sum = 0.0
    valid_l1_count = 0
    first_visual_batch = None
    with torch.no_grad():
        for vdict in dl_valid:
            v_hr = vdict["gt"].to(cfg.device)
            v_lms = vdict["lms"].to(cfg.device)
            v_pan = vdict["pan"].to(cfg.device)
            v_cond = _diffusion_condition(stage, v_hr, v_lms, v_pan)
            sr, _ = diffusion(v_cond, mode="ddim_sample", section_counts=cfg.section_counts)
            sr = (sr * data_range_width + v_lms).clamp(*cfg.data_range)
            valid_l1_sum += torch.nn.functional.l1_loss(sr, v_hr, reduction="sum").item()
            valid_l1_count += v_hr.numel()
            if first_visual_batch is None:
                first_visual_batch = (sr.detach(), v_hr.detach(), v_lms.detach(), v_pan.detach())
    return valid_l1_sum / max(valid_l1_count, 1), first_visual_batch


def train_kenet(cfg):
    seed_everything(cfg.seed)
    logger = _make_logger(cfg, "kenet_noema")
    dataset_name = cfg.dataset_name
    _common_info(cfg, logger, dataset_name)

    image_channels = cfg.image_n_channel_dict[dataset_name]
    kenet = KENet(lms_channel=image_channels, pan_channel=1)
    if cfg.pretrain_weight is not None:
        model_load(cfg.pretrain_weight, kenet, strict=False, device=cfg.device)
        logger.print(f"load pretrain main weight from {cfg.pretrain_weight}")
    kenet = kenet.to(cfg.device)

    dl_train, dl_valid = _make_dataset_loaders(cfg, dataset_name)
    opt_d = torch.optim.AdamW(kenet.parameters(), lr=cfg.lr_d, weight_decay=cfg.weight_decay)
    scheduler = _make_scheduler(cfg, opt_d)
    iterations = cfg.pretrain_iterations if cfg.pretrain_iterations is not None else 0
    epochs = cfg.pretrain_epochs if cfg.pretrain_epochs is not None else 1
    latest_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"kenet_latest_{dataset_name}.pth")
    logger.print("train_kenet (no EMA)")

    while iterations < cfg.max_iterations:
        for dict_data in tqdm(dl_train, desc=f"Epoch {epochs}", unit=" batch", disable=True):
            pan = dict_data["pan"].to(cfg.device)
            lms = dict_data["lms"].to(cfg.device)
            hr = dict_data["gt"].to(cfg.device)

            opt_d.zero_grad()
            blur_kernel = kenet(lms, pan)
            blur_hr = apply_blur_kernel(hr, blur_kernel)
            l1_loss = torch.nn.functional.l1_loss(blur_hr, lms)
            l1_loss.backward()
            opt_d.step()
            scheduler.step()
            logger.log_scalar("Train/Loss", l1_loss.item(), iterations)
            iterations += 1

            if iterations % cfg.eval_interval == 0:
                kenet.eval()
                valid_l1_sum = 0.0
                valid_l1_count = 0
                first_visual_batch = None
                with torch.no_grad():
                    for vdict in dl_valid:
                        v_pan = vdict["pan"].to(cfg.device)
                        v_lms = vdict["lms"].to(cfg.device)
                        v_hr = vdict["gt"].to(cfg.device)
                        v_blur_hr = apply_blur_kernel(v_hr, kenet(v_lms, v_pan))
                        valid_l1_sum += torch.nn.functional.l1_loss(v_blur_hr, v_lms, reduction="sum").item()
                        valid_l1_count += v_lms.numel()
                        if first_visual_batch is None:
                            first_visual_batch = (v_blur_hr.detach(), v_lms.detach(), v_hr.detach(), v_pan.detach())
                current_l1 = valid_l1_sum / max(valid_l1_count, 1)
                logger.print(f"valid L1: {current_l1:.8f}")
                if first_visual_batch is not None:
                    _save_validation_images(
                        cfg,
                        dataset_name,
                        "kenet",
                        iterations,
                        *first_visual_batch,
                        image_labels={
                            "sr": "blur_hr",
                            "gt": "target_lms",
                            "lms": "gt",
                            "pan": "pan",
                            "error": "blur_error_map",
                        },
                    )
                kenet.train()
                logger.log_scalar("kenet_valid_l1", current_l1, iterations)

            if iterations % cfg.save_interval == 0:
                iter_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"kenet_iter_{iterations}_{dataset_name}.pth")
                _save_checkpoint(kenet.state_dict(), latest_ckpt_path, iter_ckpt_path, logger, "KENet", iterations)
            if iterations % cfg.log_interval == 0:
                logger.log_scalar("kenet_l1_loss", l1_loss.item(), iterations)
            if iterations >= cfg.max_iterations:
                break

        if iterations % 2000 <= 200:
            logger.print(
                f"[iter {iterations}/{cfg.max_iterations}: "
                f"d_lr {opt_d.param_groups[0]['lr']: .6f}] - kenet l1_loss {l1_loss:.6f}"
            )
        epochs += 1
    final_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"kenet_iter_{iterations}_{dataset_name}.pth")
    _save_checkpoint(kenet.state_dict(), latest_ckpt_path, final_ckpt_path, logger, "KENet", iterations)
    logger.close()


def train_m2p(cfg):
    seed_everything(cfg.seed)
    logger = _make_logger(cfg, "m2p_noema")
    dataset_name = cfg.dataset_name
    _common_info(cfg, logger, dataset_name)

    image_channels = cfg.image_n_channel_dict[dataset_name]
    m2p = M2PNet(lms_channel=image_channels, pan_channel=1)
    if cfg.pretrain_weight is not None:
        model_load(cfg.pretrain_weight, m2p, strict=False, device=cfg.device)
        logger.print(f"load pretrain main weight from {cfg.pretrain_weight}")
    m2p = m2p.to(cfg.device)

    dl_train, dl_valid = _make_dataset_loaders(cfg, dataset_name)
    opt_d = torch.optim.AdamW(m2p.parameters(), lr=cfg.lr_d, weight_decay=cfg.weight_decay)
    scheduler = _make_scheduler(cfg, opt_d)
    iterations = cfg.pretrain_iterations if cfg.pretrain_iterations is not None else 0
    epochs = cfg.pretrain_epochs if cfg.pretrain_epochs is not None else 1
    latest_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"m2p_latest_{dataset_name}.pth")
    logger.print("train_m2p (no EMA)")

    while iterations < cfg.max_iterations:
        for dict_data in tqdm(dl_train, desc=f"Epoch {epochs}", unit=" batch", disable=True):
            pan = dict_data["pan"].to(cfg.device)
            hr = dict_data["gt"].to(cfg.device)

            opt_d.zero_grad()
            pseudo_pan = m2p(hr)
            l1_loss = torch.nn.functional.l1_loss(pseudo_pan, pan)
            l1_loss.backward()
            opt_d.step()
            scheduler.step()
            logger.log_scalar("Train/Loss", l1_loss.item(), iterations)
            iterations += 1

            if iterations % cfg.eval_interval == 0:
                m2p.eval()
                valid_l1_sum = 0.0
                valid_l1_count = 0
                first_visual_batch = None
                with torch.no_grad():
                    for vdict in dl_valid:
                        v_pan = vdict["pan"].to(cfg.device)
                        v_hr = vdict["gt"].to(cfg.device)
                        v_out = m2p(v_hr)
                        valid_l1_sum += torch.nn.functional.l1_loss(v_out, v_pan, reduction="sum").item()
                        valid_l1_count += v_pan.numel()
                        if first_visual_batch is None:
                            first_visual_batch = (v_out.detach(), v_pan.detach(), v_hr.detach(), v_pan.detach())
                current_l1 = valid_l1_sum / max(valid_l1_count, 1)
                logger.print(f"valid L1: {current_l1:.8f}")
                if first_visual_batch is not None:
                    _save_validation_images(
                        cfg,
                        dataset_name,
                        "m2p",
                        iterations,
                        *first_visual_batch,
                        image_labels={
                            "sr": "pseudo_pan",
                            "gt": "target_pan",
                            "lms": "gt",
                            "pan": "input_pan",
                            "error": "pan_error_map",
                        },
                    )
                m2p.train()
                logger.log_scalar("m2p_valid_l1", current_l1, iterations)

            if iterations % cfg.save_interval == 0:
                iter_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"m2p_iter_{iterations}_{dataset_name}.pth")
                _save_checkpoint(m2p.state_dict(), latest_ckpt_path, iter_ckpt_path, logger, "M2PNet", iterations)
            if iterations % cfg.log_interval == 0:
                logger.log_scalar("m2p_l1_loss", l1_loss.item(), iterations)
            if iterations >= cfg.max_iterations:
                break

        if iterations % 2000 <= 200:
            logger.print(
                f"[iter {iterations}/{cfg.max_iterations}: "
                f"d_lr {opt_d.param_groups[0]['lr']: .6f}] - m2p l1_loss {l1_loss:.6f}"
            )
        epochs += 1
    final_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"m2p_iter_{iterations}_{dataset_name}.pth")
    _save_checkpoint(m2p.state_dict(), latest_ckpt_path, final_ckpt_path, logger, "M2PNet", iterations)
    logger.close()


def _train_diffusion_stage(cfg, stage):
    model_cls = SRINOBase if stage == "stage1" else SRINO

    seed_everything(cfg.seed)
    logger = _make_logger(cfg, f"train_{stage}")
    dataset_name = cfg.dataset_name
    _common_info(cfg, logger, dataset_name)

    image_channels = cfg.image_n_channel_dict[dataset_name]
    if stage == "stage2":
        _resolve_pretrained_for_stage2(cfg, logger, dataset_name)
    model_kwargs = dict(
        in_channel=image_channels,
        out_channel=image_channels,
        lms_channel=image_channels,
        self_condition=True,
    )
    if stage == "stage2":
        model_kwargs.update(
            pretrained_stage1=cfg.pretrained_stage1,
            pretrained_kenet=cfg.pretrained_kenet,
            pretrained_m2p=cfg.pretrained_m2p,
            pan_channel=1,
            freeze_subnets=cfg.freeze_subnets,
            residual_scale=cfg.data_range[1] - cfg.data_range[0],
        )
    denoise_fn = model_cls(**model_kwargs)
    logger.print(f"model: {model_cls.__name__}")

    if cfg.pretrain_weight is not None:
        model_load(cfg.pretrain_weight, denoise_fn, strict=False, device=cfg.device)
        logger.print(f"load pretrain main weight from {cfg.pretrain_weight}")

    dl_train, dl_valid = _make_dataset_loaders(cfg, dataset_name)
    diffusion = _make_diffusion(cfg, denoise_fn, image_channels, cfg.loss_type)
    ema_updater = EmaUpdater(diffusion, deepcopy(diffusion), decay=cfg.ema_decay, start_iter=cfg.ema_start_iter)
    opt_d = torch.optim.AdamW(denoise_fn.parameters(), lr=cfg.lr_d, weight_decay=cfg.weight_decay)
    scheduler = _make_scheduler(cfg, opt_d)

    iterations = cfg.pretrain_iterations if cfg.pretrain_iterations is not None else 0
    epochs = cfg.pretrain_epochs if cfg.pretrain_epochs is not None else 1
    latest_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"{stage}_latest_{dataset_name}.pth")
    data_range_width = cfg.data_range[1] - cfg.data_range[0]

    while iterations < cfg.max_iterations:
        for dict_data in tqdm(dl_train, desc=f"Epoch {epochs}", unit=" batch", disable=True):
            hr = dict_data["gt"].to(cfg.device)
            lms = dict_data["lms"].to(cfg.device)
            pan = dict_data["pan"].to(cfg.device)
            cond = _diffusion_condition(stage, hr, lms, pan)
            residual = (hr - lms) / data_range_width

            opt_d.zero_grad()
            diff_loss, _ = diffusion(residual, cond=cond)
            diff_loss = diff_loss.mean()
            diff_loss.backward()
            torch.nn.utils.clip_grad_norm_(denoise_fn.parameters(), cfg.grad_clip_norm)
            opt_d.step()
            ema_updater.update(iterations)
            scheduler.step()
            logger.log_scalar("Train/Loss", diff_loss.item(), iterations)
            iterations += 1

            if iterations % cfg.eval_interval == 0:
                current_l1, first_visual_batch = _validate_diffusion_stage(
                    cfg,
                    stage,
                    ema_updater.ema_model,
                    dl_valid,
                    data_range_width,
                )
                logger.print(f"valid L1: {current_l1:.8f}")
                logger.log_scalar(f"{stage}_valid_l1", current_l1, iterations)
                if first_visual_batch is not None:
                    _save_validation_images(
                        cfg,
                        dataset_name,
                        stage,
                        iterations,
                        *first_visual_batch,
                    )
                diffusion.train()

            if iterations % cfg.save_interval == 0:
                iter_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"{stage}_iter_{iterations}_{dataset_name}.pth")
                _save_checkpoint(
                    ema_updater.ema_state_dict,
                    latest_ckpt_path,
                    iter_ckpt_path,
                    logger,
                    stage,
                    iterations,
                )

            if iterations % cfg.log_interval == 0:
                logger.log_scalar("denoised_loss", diff_loss.item(), iterations)
            if iterations >= cfg.max_iterations:
                break

        if iterations % 2000 <= 200:
            logger.print(
                f"[iter {iterations}/{cfg.max_iterations}: "
                + f"d_lr {opt_d.param_groups[0]['lr']: .6f}] - "
                + f"denoise loss {diff_loss:.6f} "
            )
        epochs += 1
    final_ckpt_path = os.path.join(cfg.ckpt_save_dir, f"{stage}_iter_{iterations}_{dataset_name}.pth")
    _save_checkpoint(ema_updater.ema_state_dict, latest_ckpt_path, final_ckpt_path, logger, stage, iterations)
    logger.close()


def train_stage1(cfg):
    _train_diffusion_stage(cfg, "stage1")


def train_stage2(cfg):
    _train_diffusion_stage(cfg, "stage2")
