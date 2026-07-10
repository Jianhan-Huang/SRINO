from __future__ import annotations

import os
import shutil
import time
from types import SimpleNamespace
from typing import Any

import torch
import yaml


class Config(SimpleNamespace):
    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def _namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return Config(**{k: _namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_namespace(v) for v in value]
    return value


def _mkdir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def load_yaml_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return _namespace(data)


def build_runtime_config(config_path: str, mode: str, stage: str, test_type: str | None = None) -> Config:
    raw = load_yaml_config(config_path)
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))
    output_root = raw.project.output_root
    if not os.path.isabs(output_root):
        output_root = os.path.join(project_dir, output_root)
    dataset_name = raw.data.dataset_name
    run_kind = stage if mode == "train" else (test_type or raw.test.test_type)
    timestamp = time.strftime("%m-%d_%H-%M-%S", time.localtime())
    run_name = f"{timestamp}_{mode}_{run_kind}_{dataset_name}"
    project_name = raw.project.name
    run_dir = _mkdir(os.path.join(output_root, project_name, run_name))

    cfg = Config()
    cfg.test = test_type or raw.test.test_type
    cfg.project_name = project_name
    cfg.output_root = output_root
    cfg.run_dir = run_dir
    cfg.log_dir = _mkdir(os.path.join(run_dir, "logs"))
    cfg.tensorboard_dir = _mkdir(os.path.join(run_dir, "tensorboard"))
    cfg.visual_dir = _mkdir(os.path.join(run_dir, "visuals"))
    if mode == "train":
        cfg.ckpt_save_dir = _mkdir(os.path.join(run_dir, "checkpoints", stage))
    else:
        cfg.mat_dir = _mkdir(os.path.join(run_dir, "mat"))

    cfg.dataset_name = dataset_name
    cfg.train_dataset_path = raw.data.train_dataset_path
    cfg.valid_dataset_path = raw.data.valid_dataset_path
    cfg.test_dataset_path = (
        raw.data.test_full_dataset_path
        if cfg.test == "full"
        else raw.data.test_reduce_dataset_path
    )
    cfg.division_dict = {dataset_name: raw.data.division}
    cfg.image_n_channel_dict = {dataset_name: raw.data.channels}
    cfg.rgb_channel = {dataset_name: raw.data.rgb_channels}
    cfg.data_range = tuple(float(v) for v in raw.data.get("data_range", [0.0, 1.0]))
    if len(cfg.data_range) != 2 or cfg.data_range[0] >= cfg.data_range[1]:
        raise ValueError("data.data_range must be two ascending numbers, for example [0.0, 1.0]")
    cfg.evaluation = raw.evaluation

    cfg.batch_size = raw.training.batch_size
    cfg.device = raw.training.get("device", "cuda:0" if torch.cuda.is_available() else "cpu")
    cfg.seed = raw.training.seed
    cfg.schedule_type = raw.training.schedule_type
    cfg.n_steps = raw.training.n_steps
    cfg.self_condition_prob = float(raw.training.get("self_condition_prob", 0.5))
    if not 0.0 <= cfg.self_condition_prob <= 1.0:
        raise ValueError("training.self_condition_prob must be in [0, 1]")
    stage_cfg = raw.training.stages.get(stage, Config())
    cfg.max_iterations = stage_cfg.max_iterations
    cfg.lr_d = stage_cfg.lr_d
    cfg.weight_decay = raw.training.weight_decay
    cfg.ema_decay = raw.training.ema_decay
    cfg.ema_start_iter = raw.training.ema_start_iter
    cfg.grad_clip_norm = raw.training.grad_clip_norm
    cfg.num_workers = raw.training.num_workers
    cfg.valid_batch_size = raw.training.valid_batch_size
    cfg.log_interval = raw.training.log_interval
    cfg.save_interval = stage_cfg.save_interval
    cfg.scheduler_milestones = stage_cfg.scheduler_milestones
    cfg.scheduler_gamma = stage_cfg.scheduler_gamma
    cfg.pretrain_weight = raw.training.pretrain_weight
    cfg.pretrain_iterations = raw.training.pretrain_iterations
    cfg.pretrain_epochs = raw.training.pretrain_epochs

    cfg.eval_interval = stage_cfg.eval_interval
    cfg.loss_type = stage_cfg.loss_type

    stage2_cfg = raw.training.stages.stage2
    cfg.pretrained_stage1 = stage2_cfg.pretrained_stage1
    cfg.pretrained_kenet = stage2_cfg.pretrained_kenet
    cfg.pretrained_m2p = stage2_cfg.pretrained_m2p
    cfg.freeze_subnets = stage2_cfg.get("freeze_subnets", True)
    cfg.checkpoint_path = raw.test.checkpoint_path
    cfg.section_counts = raw.test.sampling.section_counts
    if mode == "train":
        visualization_cfg = stage_cfg.get("visualization")
        if visualization_cfg is None:
            raise ValueError(f"training.stages.{stage}.visualization is required")
        cfg.train_visualization_enabled = bool(visualization_cfg.save_images)
        cfg.train_visualization_max_images = int(visualization_cfg.max_images)
    cfg.save_test_images = raw.test.visualization.save_images
    cfg.max_visual_images = raw.test.visualization.max_images

    shutil.copy2(config_path, os.path.join(run_dir, "config.yaml"))
    return cfg
