"""Model construction and config -> forecaster exposing ``predict(split_dict) -> Forecast``."""
from __future__ import annotations

import numpy as np
import torch

from ..data.dataset import ICUDataset, load_split
from ..eval.metrics import Forecast
from ..train.utils import get_device, load_checkpoint, run_dir
from .baselines import BASELINES

STATIC_DIM = 12


def build_model(cfg: dict, context_hours: int = 24) -> torch.nn.Module:
    kind, kw = cfg["model"], dict(cfg.get("model_args", {}))
    if kind == "gru":
        from .gru import GRUForecaster
        return GRUForecaster(STATIC_DIM, context_hours=context_hours, **kw)
    if kind == "transformer":
        from .transformer import TransformerForecaster
        return TransformerForecaster(STATIC_DIM, context_hours=context_hours, **kw)
    if kind == "gru_classifier":
        from .gru_classifier import GRUClassifier
        return GRUClassifier(STATIC_DIM, context_hours=context_hours, **kw)
    if kind == "rssm":
        from .rssm import RSSM
        return RSSM(STATIC_DIM, context_hours=context_hours, **kw)
    raise ValueError(f"unknown neural model {kind!r}")


class TorchForecaster:
    """Batched inference wrapper. model.forecast(batch) returns either
    (mean, var) of shape [B,H,D] or (comp_mean, comp_var) of shape [S,B,H,D]."""

    def __init__(self, model: torch.nn.Module, device, batch_size: int = 256):
        self.model, self.device, self.bs = model.to(device).eval(), device, batch_size

    @torch.no_grad()
    def predict(self, d: dict) -> Forecast:
        ds = ICUDataset(d)
        means, vars_ = [], []
        for i in range(0, len(ds), self.bs):
            batch = {k: v[i:i + self.bs].to(self.device) for k, v in
                     {"x": ds.x, "m": ds.m, "delta": ds.delta, "static": ds.s, "y": ds.y}.items()}
            a, b = self.model.forecast(batch)
            means.append(a.float().cpu().numpy())
            vars_.append(b.float().cpu().numpy())
        if means[0].ndim == 4:
            return Forecast.from_mixture(np.concatenate(means, 1).astype(np.float64),
                                         np.concatenate(vars_, 1).astype(np.float64))
        return Forecast(np.concatenate(means).astype(np.float64), np.concatenate(vars_).astype(np.float64))


def load_trained(cfg: dict, seed: int, context_hours: int, device=None):
    device = device or get_device(cfg.get("device", "auto"))
    ckpt = load_checkpoint(run_dir(cfg, seed) / "best.pt", map_location=device)
    model = build_model(cfg, context_hours)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), device


def get_forecaster(cfg: dict, seed: int, processed: str, context_hours: int):
    kind = cfg["model"]
    if kind in BASELINES:
        # deterministic, fitted on train only; seed is irrelevant
        return BASELINES[kind](context_hours).fit(load_split(processed, "train"))
    model, device = load_trained(cfg, seed, context_hours)
    torch.manual_seed(seed)  # sampling-based forecasts (RSSM) are reproducible per seed
    return TorchForecaster(model, device)
