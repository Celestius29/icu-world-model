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
    if kind == "grud":
        from .gru import GRUForecaster
        return GRUForecaster(STATIC_DIM, context_hours=context_hours, cell="grud", **kw)
    if kind == "deepar":
        from .deepar import DeepARForecaster
        return DeepARForecaster(STATIC_DIM, context_hours=context_hours, **kw)
    if kind == "mtan":
        from .mtan import MTANForecaster
        return MTANForecaster(STATIC_DIM, context_hours=context_hours, **kw)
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

    @torch.no_grad()
    def predict_to_store(self, d: dict, context_hours: int, path, meta: dict, seed: int = 0,
                         log=print) -> None:
        """Chunked inference straight into a prediction store (see eval/predstore.py).

        Patients are processed in chunks of ``self.bs`` and only observed-cell mixture
        components are kept, so host memory stays bounded. With the same chunk size and
        global torch seed this draws exactly the rollouts that ``predict`` draws.
        """
        from ..data.dataset import forecast_targets
        from ..eval.predstore import StoreWriter, gaussian_quantiles, mixture_quantiles
        ds = ICUDataset(d)
        y, m, y_raw = forecast_targets(d, context_hours)
        rng = np.random.default_rng(seed)
        writer = None
        for i in range(0, len(ds), self.bs):
            batch = {k: v[i:i + self.bs].to(self.device) for k, v in
                     {"x": ds.x, "m": ds.m, "delta": ds.delta, "static": ds.s, "y": ds.y}.items()}
            a, b = self.model.forecast(batch)
            a, b = a.float().cpu().numpy(), b.float().cpu().numpy()
            del batch
            if writer is None:
                writer = StoreWriter(m, y, y_raw, d["record_id"], mixture=a.ndim == 4)
            if a.ndim == 4:
                cm, cv = a.astype(np.float64), b.astype(np.float64)
                mean = cm.mean(0)
                var = np.maximum((cv + cm ** 2).mean(0) - mean ** 2, 1e-8)
                writer.add(i, mean, var, mixture_quantiles(a, b, rng), a, b)
            else:
                writer.add(i, a.astype(np.float64), b.astype(np.float64), gaussian_quantiles(a, b))
            log(f"  chunk {i // self.bs + 1}/{-(-len(ds) // self.bs)} done")
        writer.save(path, {**meta, "chunk": self.bs})


def load_trained(cfg: dict, seed: int, context_hours: int, device=None, runs_root: str = "runs"):
    device = device or get_device(cfg.get("device", "auto"))
    ckpt = load_checkpoint(run_dir(cfg, seed, runs_root) / "best.pt", map_location=device)
    model = build_model(cfg, context_hours)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), device


def get_forecaster(cfg: dict, seed: int, processed: str, context_hours: int,
                   runs_root: str = "runs", batch_size: int = 256):
    kind = cfg["model"]
    if kind in BASELINES:
        # deterministic, fitted on train only; seed is irrelevant
        return BASELINES[kind](context_hours, **cfg.get("model_args", {})).fit(load_split(processed, "train"))
    model, device = load_trained(cfg, seed, context_hours, runs_root=runs_root)
    torch.manual_seed(seed)  # sampling-based forecasts (RSSM) are reproducible per seed
    return TorchForecaster(model, device, batch_size=batch_size)
