"""Prediction store: one .npz per (model, seed, split) holding everything needed to
recompute every metric without a GPU.

Contents
  record_id   [N]            int64
  mean, var   [N, H, D]      float32   predictive mean / variance (mixture: its moments)
  q           [Q, N, H, D]   float16   predictive quantiles at levels `qs` (for plots)
  qs          [Q]            float64
  cell_idx    [n_obs]        int64     flat index into [N, H, D] of observed target cells
  y, y_raw    [n_obs]        float64   targets (normalised / original units) at those cells
  comp_mean   [S, n_obs]     float16   mixture components at observed cells (mixtures only)
  comp_var    [S, n_obs]     float16
  meta        ()             str       JSON: model, seed, split, kind, chunk, n_samples, ...

Gaussian forecasts (LOCF, Mean, GRU, Transformer) carry no components: their scores are
closed form in (mean, var).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

from ..utils.io import atomic_savez

QS = (0.05, 0.25, 0.5, 0.75, 0.95)
VAR_FLOOR16 = 1e-6  # float16 keeps ~3 significant digits down to 6e-8; floor tiny variances


def store_path(root: str | Path, model: str, seed: int, split: str) -> Path:
    return Path(root) / "store" / f"{model}_seed{seed}_{split}.npz"


def gaussian_quantiles(mean: np.ndarray, var: np.ndarray, qs=QS) -> np.ndarray:
    sd = np.sqrt(var)
    return np.stack([mean + norm.ppf(q) * sd for q in qs]).astype(np.float16)


def mixture_quantiles(comp_mean: np.ndarray, comp_var: np.ndarray, rng, n_per_comp: int = 4,
                      qs=QS) -> np.ndarray:
    """Sample quantiles of an equal-weight Gaussian mixture; comps [S, ...] -> [Q, ...]."""
    eps = rng.standard_normal((n_per_comp,) + comp_mean.shape, dtype=np.float32)
    x = (comp_mean[None] + np.sqrt(comp_var)[None] * eps).reshape((-1,) + comp_mean.shape[1:])
    return np.quantile(x, qs, axis=0).astype(np.float16)


class StoreWriter:
    """Accumulates per-chunk predictions; only observed cells keep mixture components."""

    def __init__(self, target_mask: np.ndarray, y: np.ndarray, y_raw: np.ndarray,
                 record_id: np.ndarray, mixture: bool, qs=QS):
        self.mask = target_mask > 0
        n, h, d = self.mask.shape
        self.shape = (n, h, d)
        self.mean = np.full((n, h, d), np.nan, np.float32)
        self.var = np.full((n, h, d), np.nan, np.float32)
        self.q = np.full((len(qs), n, h, d), np.nan, np.float16)
        self.qs = np.asarray(qs, np.float64)
        self.cell_idx = np.flatnonzero(self.mask.reshape(-1))
        self.y = y.reshape(-1)[self.cell_idx].astype(np.float64)
        self.y_raw = y_raw.reshape(-1)[self.cell_idx].astype(np.float64)
        self.record_id = record_id
        self.mixture = mixture
        self.comp_mean, self.comp_var = [], []
        self._filled = np.zeros(n, bool)

    def add(self, start: int, mean, var, q, comp_mean=None, comp_var=None) -> None:
        """mean/var [B,H,D]; q [Q,B,H,D]; comp_* [S,B,H,D] (mixture) for patients start..start+B."""
        b = mean.shape[0]
        if self._filled[start:start + b].any():
            raise ValueError("chunks must not overlap")
        sl = slice(start, start + b)
        self.mean[sl], self.var[sl], self.q[:, sl] = mean, var, q
        self._filled[sl] = True
        if self.mixture:
            s = comp_mean.shape[0]
            m = self.mask[sl].reshape(-1)
            self.comp_mean.append(comp_mean.reshape(s, -1)[:, m].astype(np.float16))
            cv = np.maximum(comp_var.reshape(s, -1)[:, m], VAR_FLOOR16)
            self.comp_var.append(cv.astype(np.float16))

    def save(self, path: str | Path, meta: dict) -> None:
        if not self._filled.all():
            raise ValueError(f"store incomplete: {int((~self._filled).sum())} patients missing")
        arrays = dict(record_id=self.record_id, mean=self.mean, var=self.var, q=self.q,
                      qs=self.qs, cell_idx=self.cell_idx, y=self.y, y_raw=self.y_raw,
                      meta=np.array(json.dumps({**meta, "kind": "mixture" if self.mixture else "gaussian",
                                                "shape": list(self.shape)})))
        if self.mixture:
            # chunks are appended in patient order, so concatenation matches cell_idx order
            arrays["comp_mean"] = np.concatenate(self.comp_mean, 1)
            arrays["comp_var"] = np.concatenate(self.comp_var, 1)
        atomic_savez(path, **arrays)


@dataclass
class Store:
    record_id: np.ndarray
    mean: np.ndarray
    var: np.ndarray
    q: np.ndarray
    qs: np.ndarray
    cell_idx: np.ndarray
    y: np.ndarray
    y_raw: np.ndarray
    meta: dict
    comp_mean: np.ndarray | None = None
    comp_var: np.ndarray | None = None

    @property
    def is_mixture(self) -> bool:
        return self.comp_mean is not None

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.meta["shape"])

    def cell_coords(self):
        """(patient, hour, variable) index of each observed cell."""
        return np.unravel_index(self.cell_idx, self.shape)


def load_store(path: str | Path, components: bool = True) -> Store:
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        kw = {k: f[k] for k in ("record_id", "mean", "var", "q", "qs", "cell_idx", "y", "y_raw")}
        if components and "comp_mean" in f.files:
            kw["comp_mean"], kw["comp_var"] = f["comp_mean"], f["comp_var"]
    return Store(meta=meta, **kw)


def store_from_forecast(fc, d: dict, context_hours: int, path, meta: dict, seed: int = 0,
                        chunk: int = 256) -> None:
    """Write a store from an in-memory Forecast (non-learned baselines)."""
    from ..data.dataset import forecast_targets
    y, m, y_raw = forecast_targets(d, context_hours)
    w = StoreWriter(m, y, y_raw, d["record_id"], mixture=fc.is_mixture)
    rng = np.random.default_rng(seed)
    for i in range(0, len(y), chunk):
        f = fc.subset(slice(i, i + chunk))
        q = (mixture_quantiles(f.comp_mean, f.comp_var, rng) if f.is_mixture
             else gaussian_quantiles(f.mean, f.var))
        w.add(i, f.mean, f.var, q, f.comp_mean, f.comp_var)
    w.save(path, {**meta, "chunk": chunk})
