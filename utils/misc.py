import glob
import os
import random

import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int) -> None:
    """Seed all RNGs and require deterministic PyTorch algorithms."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy from the deterministic DataLoader worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def dict_to_str(d):
    return ", ".join(f"{k}: {v.item() if isinstance(v, torch.Tensor) else v}" for k, v in d.items())


def to_numpy(*args):
    return [arg.detach().cpu().numpy() if isinstance(arg, torch.Tensor) else arg for arg in args]


def safe_torch_load(path: str, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError as exc:
        if "weights_only" in str(exc):
            raise RuntimeError(
                "This project requires a PyTorch version that supports "
                "torch.load(..., weights_only=True) for safe checkpoint loading."
            ) from exc
        raise


def model_load(path: str, model: nn.Module, strict: bool = True, device: str = None) -> nn.Module:
    if device is None:
        device = next(model.parameters()).device
    params = safe_torch_load(path, map_location=device)
    model.load_state_dict(params, strict=strict)
    return model


def _is_auto_path(path):
    return path is None or str(path).strip() == "" or str(path).strip().lower() == "auto"


def find_latest_checkpoint(output_root, project_name, stage, dataset_name):
    pattern = os.path.join(
        output_root,
        project_name,
        f"*_train_{stage}_{dataset_name}",
        "checkpoints",
        stage,
        f"{stage}_latest_{dataset_name}.pth",
    )
    candidates = glob.glob(pattern)
    if not candidates:
        return None

    def sort_key(path):
        run_dir = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path))))
        return (os.path.getmtime(path), run_dir)

    return max(candidates, key=sort_key)


def resolve_checkpoint_path(path, output_root, project_name, stage, dataset_name):
    if not _is_auto_path(path) and os.path.exists(path):
        return path
    latest = find_latest_checkpoint(output_root, project_name, stage, dataset_name)
    if latest is not None:
        return latest
    if _is_auto_path(path):
        raise FileNotFoundError(
            f"No latest checkpoint found for stage={stage}, dataset={dataset_name} under "
            f"{os.path.join(output_root, project_name)}."
        )
    raise FileNotFoundError(f"Checkpoint path does not exist and no automatic fallback was found: {path}")
