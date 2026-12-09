"""Seeding, config, device and checkpoint helpers."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int, deterministic: bool = True) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(open(path))
    cfg["_path"] = str(path)
    return cfg


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def run_dir(cfg: dict, seed: int, root: str = "runs") -> Path:
    return Path(root) / cfg["name"] / f"seed{seed}"


def save_checkpoint(path: Path, model: torch.nn.Module, cfg: dict, extra: dict | None = None):
    from ..utils.io import atomic_torch_save
    atomic_torch_save(path, {"state_dict": model.state_dict(), "config": cfg, **(extra or {})})


def load_checkpoint(path: Path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)
