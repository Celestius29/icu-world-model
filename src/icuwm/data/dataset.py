"""Loading cached splits and building the 24h-context / 24h-forecast task."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .normalize import Normalizer
from .variables import TARGET_INDEX

KEYS = ["record_id", "values", "values_raw", "mask", "delta", "static", "static_mask",
        "y_death", "saps", "sofa", "los"]


def load_split(processed: str | Path, split: str) -> dict[str, np.ndarray]:
    with np.load(Path(processed) / f"{split}.npz") as f:
        return {k: f[k] for k in KEYS}


def load_normalizer(processed: str | Path) -> Normalizer:
    return Normalizer.from_dict(json.load(open(Path(processed) / "norm_stats.json")))


def forecast_targets(d: dict, context_hours: int = 24):
    """Targets for hours [context_hours, 48) on the 36 target variables.

    Returns (y [N,H,36] normalised, m [N,H,36], y_raw [N,H,36] original units).
    """
    sl = (slice(None), slice(context_hours, None), TARGET_INDEX)
    return d["values"][sl], d["mask"][sl], d["values_raw"][sl]


class ICUDataset(Dataset):
    """Full 48h sequences as float tensors; models slice context/forecast themselves."""

    def __init__(self, d: dict):
        self.x = torch.from_numpy(d["values"]).float()
        self.m = torch.from_numpy(d["mask"]).float()
        self.delta = torch.from_numpy(d["delta"]).float()
        self.s = torch.from_numpy(d["static"]).float()
        self.y = torch.from_numpy(d["y_death"]).float()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"x": self.x[i], "m": self.m[i], "delta": self.delta[i], "static": self.s[i],
                "y": self.y[i]}
