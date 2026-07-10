from __future__ import annotations

import os
import time
from functools import partial

import h5py
import numpy as np
import torch
from PIL import Image
from scipy.io import savemat
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.pan_dataset import PanDataset
from diffusion.diffusion_ddpm_pan import GaussianDiffusion, make_beta_schedule
from models.srino import SRINO
from utils.evaluation_io import save_metric_outputs
from utils.logger import TensorboardLogger
from utils.metric import (
    EvaluationConfig,
    FullResolutionEvaluator,
    ReducedResolutionEvaluator,
    chw_to_hwc,
)
from utils.misc import resolve_checkpoint_path, safe_torch_load, seed_everything, seed_worker
from utils.visualization import gray_tensor_to_uint8, rgb_tensor_to_uint8, to_unit_range


def _make_logger(cfg, name):
    timestamp = time.strftime("%m-%d_%H-%M", time.localtime())
    return TensorboardLogger(
        cfg.tensorboard_dir,
        os.path.join(cfg.log_dir, f"{timestamp}-{name}.log"),
    )


def _load_diffusion(cfg, dataset_name):
    image_channels = cfg.image_n_channel_dict[dataset_name]
    denoise_fn = SRINO(
        in_channel=image_channels,
        out_channel=image_channels,
        lms_channel=image_channels,
        pan_channel=1,
        self_condition=True,
        residual_scale=cfg.data_range[1] - cfg.data_range[0],
    )
    diffusion = GaussianDiffusion(
        denoise_fn,
        channels=image_channels,
        loss_type=cfg.loss_type,
        self_condition_prob=cfg.self_condition_prob,
    )
    diffusion.set_new_noise_schedule(
        make_beta_schedule(cfg.schedule_type or "cosine", cfg.n_steps, cosine_s=8e-3)
    )
    diffusion = diffusion.to(cfg.device)
    state_dict = safe_torch_load(cfg.checkpoint_path, map_location=cfg.device)
    diffusion.model.load_state_dict(state_dict, strict=True)
    return diffusion


def _make_loader(cfg, dataset_name, full_res):
    generator = torch.Generator()
    generator.manual_seed(0)
    dataset_factory = partial(
        PanDataset,
        full_res=full_res,
        data_range=cfg.data_range,
        division=cfg.division_dict[dataset_name],
        channels=cfg.image_n_channel_dict[dataset_name],
    )
    with h5py.File(cfg.test_dataset_path, "r") as h5_file:
        dataset = dataset_factory(h5_file)
        raw_data = {
            "ms": h5_file["ms"][:],
            "lms": h5_file["lms"][:],
            "pan": h5_file["pan"][:],
        }
        if not full_res:
            raw_data["gt"] = h5_file["gt"][:]
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    return raw_data, loader


def _save_reduced_visuals(cfg, dataset_name, index, sr, gt, lms, pan):
    if not cfg.save_test_images or index > cfg.max_visual_images:
        return
    save_dir = os.path.join(cfg.visual_dir, "test", "reduced")
    os.makedirs(save_dir, exist_ok=True)
    rgb_channels = cfg.rgb_channel[dataset_name]
    prefix = f"{index - 1:03d}"
    Image.fromarray(rgb_tensor_to_uint8(sr, rgb_channels, cfg.data_range)).save(
        os.path.join(save_dir, f"{prefix}_sr.png")
    )
    Image.fromarray(rgb_tensor_to_uint8(gt, rgb_channels, cfg.data_range)).save(
        os.path.join(save_dir, f"{prefix}_gt.png")
    )
    Image.fromarray(rgb_tensor_to_uint8(lms, rgb_channels, cfg.data_range)).save(
        os.path.join(save_dir, f"{prefix}_lms.png")
    )
    Image.fromarray(gray_tensor_to_uint8(pan, cfg.data_range)).save(
        os.path.join(save_dir, f"{prefix}_pan.png")
    )
    error_map = (to_unit_range(sr, cfg.data_range) - to_unit_range(gt, cfg.data_range)).abs().mean(
        dim=1, keepdim=True
    )
    Image.fromarray(gray_tensor_to_uint8(error_map, cfg.data_range, normalized=False)).save(
        os.path.join(save_dir, f"{prefix}_error_map.png")
    )


def _save_full_visuals(cfg, dataset_name, index, sr, lms, pan):
    if not cfg.save_test_images or index > cfg.max_visual_images:
        return
    save_dir = os.path.join(cfg.visual_dir, "test", "full")
    os.makedirs(save_dir, exist_ok=True)
    rgb_channels = cfg.rgb_channel[dataset_name]
    prefix = f"{index - 1:03d}"
    Image.fromarray(rgb_tensor_to_uint8(sr, rgb_channels, cfg.data_range)).save(
        os.path.join(save_dir, f"{prefix}_sr.png")
    )
    Image.fromarray(rgb_tensor_to_uint8(lms, rgb_channels, cfg.data_range)).save(
        os.path.join(save_dir, f"{prefix}_lms.png")
    )
    Image.fromarray(gray_tensor_to_uint8(pan, cfg.data_range)).save(
        os.path.join(save_dir, f"{prefix}_pan.png")
    )


def _sr_tensor_to_hwc(sr, cfg, dataset_name) -> np.ndarray:
    division = cfg.division_dict[dataset_name]
    sr_unit = to_unit_range(sr, cfg.data_range).cpu().numpy()
    sr_raw = np.clip(sr_unit * division, 0.0, division)
    return np.transpose(sr_raw.squeeze(0), (1, 2, 0))


@torch.inference_mode()
def test(cfg):
    seed_everything(0)
    torch.cuda.empty_cache()
    logger = _make_logger(cfg, "TEST")
    dataset_name = cfg.dataset_name
    evaluation_config = EvaluationConfig.from_runtime_config(cfg)
    cfg.checkpoint_path = resolve_checkpoint_path(
        cfg.checkpoint_path,
        cfg.output_root,
        cfg.project_name,
        "stage2",
        dataset_name,
    )
    logger.print(f"[TEST] run dir = {cfg.run_dir}")
    logger.print(f"[TEST] dataset = {dataset_name}")
    logger.print(f"[TEST] Loading checkpoint from {cfg.checkpoint_path}")

    raw_data, loader = _make_loader(cfg, dataset_name, full_res=False)
    diffusion = _load_diffusion(cfg, dataset_name)
    diffusion.model.eval()

    evaluator = ReducedResolutionEvaluator(evaluation_config)
    data_range_width = cfg.data_range[1] - cfg.data_range[0]
    mat_root = os.path.join(cfg.mat_dir, "reduced")
    os.makedirs(mat_root, exist_ok=True)

    for index, batch in enumerate(tqdm(loader, desc="Testing", unit="img"), 1):
        pan = batch["pan"].to(cfg.device)
        gt = batch["gt"].to(cfg.device)
        lms = batch["lms"].to(cfg.device)
        sr, _ = diffusion({"lms": lms, "pan": pan}, mode="ddim_sample", section_counts=cfg.section_counts)
        sr = (sr * data_range_width + lms).clamp(*cfg.data_range)
        sr_hwc = _sr_tensor_to_hwc(sr, cfg, dataset_name)
        savemat(os.path.join(mat_root, f"output_mulExm_{index - 1}.mat"), {"sr": sr_hwc})

        record = evaluator.evaluate(sr_hwc, chw_to_hwc(raw_data["gt"][index - 1]))
        logger.print(f"[TEST] image {index - 1}: {evaluator.summary.format_record(record)}")
        _save_reduced_visuals(cfg, dataset_name, index, sr, gt, lms, pan)

    metrics_dir = os.path.join(cfg.run_dir, "metrics")
    save_metric_outputs(metrics_dir, evaluator.summary.metric_names, evaluator.summary.records)
    logger.print("===== Test Finished =====")
    logger.print(evaluator.summary.format_summary())
    logger.print(f"[metrics] saved to {metrics_dir}")
    logger.close()


@torch.inference_mode()
def test_full(cfg):
    seed_everything(0)
    torch.cuda.empty_cache()
    logger = _make_logger(cfg, "TEST")
    dataset_name = cfg.dataset_name
    evaluation_config = EvaluationConfig.from_runtime_config(cfg)
    cfg.checkpoint_path = resolve_checkpoint_path(
        cfg.checkpoint_path,
        cfg.output_root,
        cfg.project_name,
        "stage2",
        dataset_name,
    )
    logger.print(f"[TEST-FULL] run dir = {cfg.run_dir}")
    logger.print(f"[TEST-FULL] dataset = {dataset_name}")
    logger.print(f"[TEST-FULL] Loading checkpoint from {cfg.checkpoint_path}")

    raw_data, loader = _make_loader(cfg, dataset_name, full_res=True)
    diffusion = _load_diffusion(cfg, dataset_name)
    diffusion.model.eval()

    evaluator = FullResolutionEvaluator(evaluation_config)
    data_range_width = cfg.data_range[1] - cfg.data_range[0]
    mat_root = os.path.join(cfg.mat_dir, "full")
    os.makedirs(mat_root, exist_ok=True)
    predictions = []

    for index, batch in enumerate(tqdm(loader, desc="Testing", unit="img"), 1):
        pan = batch["pan"].to(cfg.device)
        lms = batch["lms"].to(cfg.device)
        sr, _ = diffusion({"lms": lms, "pan": pan}, mode="ddim_sample", section_counts=cfg.section_counts)
        sr = (sr * data_range_width + lms).clamp(*cfg.data_range)
        sr_hwc = _sr_tensor_to_hwc(sr, cfg, dataset_name)
        savemat(os.path.join(mat_root, f"output_mulExm_{index - 1}.mat"), {"sr": sr_hwc})
        predictions.append(np.transpose(sr_hwc, (2, 0, 1))[None, ...])

        record = evaluator.evaluate(
            sr_hwc,
            chw_to_hwc(raw_data["ms"][index - 1]),
            chw_to_hwc(raw_data["lms"][index - 1]),
            chw_to_hwc(raw_data["pan"][index - 1]),
        )
        logger.print(f"[TEST-FULL] image {index - 1}: {evaluator.summary.format_record(record)}")
        _save_full_visuals(cfg, dataset_name, index, sr, lms, pan)

    checkpoint_name = os.path.splitext(os.path.basename(cfg.checkpoint_path))[0]
    savemat(
        os.path.join(cfg.mat_dir, f"test_{checkpoint_name}_full_{dataset_name}.mat"),
        {
            "ms": raw_data["ms"],
            "lms": raw_data["lms"],
            "pan": raw_data["pan"],
            "sr": np.concatenate(predictions, axis=0),
        },
    )
    metrics_dir = os.path.join(cfg.run_dir, "metrics")
    save_metric_outputs(metrics_dir, evaluator.summary.metric_names, evaluator.summary.records)
    logger.print("===== Full Test Finished =====")
    logger.print(evaluator.summary.format_summary())
    logger.print(f"[metrics] saved to {metrics_dir}")
    logger.close()
