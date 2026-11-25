"""Masked probabilistic forecast metrics.

All arrays are [N, H, D] (patients, forecast horizon, target variables) in normalised
space unless stated otherwise. Only entries with target mask == 1 contribute.

A forecast is either
  * Gaussian:  mean, var                                  (LOCF/Mean/GRU/Transformer)
  * Mixture:   comp_mean, comp_var of shape [S, N, H, D]  (RSSM: one component per
               prior rollout; equal weights). mean/var are its first two moments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

LEVELS = (0.5, 0.9)
_LOG2PI = math.log(2 * math.pi)


@dataclass
class Forecast:
    mean: np.ndarray
    var: np.ndarray
    comp_mean: np.ndarray | None = None
    comp_var: np.ndarray | None = None

    @classmethod
    def from_mixture(cls, comp_mean, comp_var):
        mean = comp_mean.mean(0)
        var = (comp_var + comp_mean ** 2).mean(0) - mean ** 2
        return cls(mean, np.maximum(var, 1e-8), comp_mean, comp_var)

    @property
    def is_mixture(self) -> bool:
        return self.comp_mean is not None

    def subset(self, idx):
        if self.is_mixture:
            return Forecast(self.mean[idx], self.var[idx], self.comp_mean[:, idx], self.comp_var[:, idx])
        return Forecast(self.mean[idx], self.var[idx])


# ---- elementwise scores -------------------------------------------------------------
def gaussian_nll(y, mu, var):
    return 0.5 * (_LOG2PI + np.log(var) + (y - mu) ** 2 / var)


def gaussian_crps(y, mu, sigma):
    """Closed-form CRPS of N(mu, sigma^2) (Gneiting & Raftery 2007)."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))


def sample_crps(y, samples):
    """CRPS from samples [S, ...]: E|X - y| - 0.5 E|X - X'| (sorted-sample estimator)."""
    s = samples.shape[0]
    xs = np.sort(samples, axis=0)
    term1 = np.abs(xs - y[None]).mean(0)
    w = (2 * np.arange(1, s + 1) - s - 1).reshape((s,) + (1,) * y.ndim)
    term2 = (w * xs).sum(0) / (s * s)  # = 0.5 * E|X - X'|
    return term1 - term2


def mixture_nll(y, comp_mean, comp_var):
    """-log (1/S) sum_s N(y; mu_s, var_s)."""
    ll = -gaussian_nll(y[None], comp_mean, comp_var)
    return -(logsumexp(ll, axis=0) - math.log(comp_mean.shape[0]))


def _mixture_samples(fc: Forecast, n_per_comp: int, rng) -> np.ndarray:
    eps = rng.standard_normal((n_per_comp,) + fc.comp_mean.shape).astype(np.float32)
    x = fc.comp_mean[None] + np.sqrt(fc.comp_var)[None] * eps
    return x.reshape((-1,) + fc.comp_mean.shape[1:])


def elementwise_scores(y, fc: Forecast, n_per_comp: int = 4, seed: int = 0,
                       chunk: int = 256) -> dict[str, np.ndarray]:
    """Per-entry scores [N,H,D]: abs_err, sq_err, nll, crps, cover@level (0/1)."""
    rng = np.random.default_rng(seed)
    out = {"abs_err": np.abs(y - fc.mean), "sq_err": (y - fc.mean) ** 2}
    if not fc.is_mixture:
        sd = np.sqrt(fc.var)
        out["nll"] = gaussian_nll(y, fc.mean, fc.var)
        out["crps"] = gaussian_crps(y, fc.mean, sd)
        for p in LEVELS:
            z = norm.ppf(0.5 + p / 2)
            out[f"cover{int(p * 100)}"] = (np.abs(y - fc.mean) <= z * sd).astype(np.float32)
        return out
    # mixture: exact NLL, moment-matched Gaussian NLL, sample CRPS and quantile coverage
    n = y.shape[0]
    keys = ["nll", "nll_gauss", "crps"] + [f"cover{int(p * 100)}" for p in LEVELS]
    for k in keys:
        out[k] = np.empty_like(y)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        f, yy = fc.subset(sl), y[sl]
        out["nll"][sl] = mixture_nll(yy, f.comp_mean, f.comp_var)
        out["nll_gauss"][sl] = gaussian_nll(yy, f.mean, f.var)
        x = _mixture_samples(f, n_per_comp, rng)
        out["crps"][sl] = sample_crps(yy, x)
        for p in LEVELS:
            lo, hi = np.quantile(x, [0.5 - p / 2, 0.5 + p / 2], axis=0)
            out[f"cover{int(p * 100)}"][sl] = ((yy >= lo) & (yy <= hi)).astype(np.float32)
    return out


# ---- masked aggregation -------------------------------------------------------------
def _finalise(name: str, s: float, n: float) -> float:
    if n == 0:
        return float("nan")
    v = s / n
    return math.sqrt(v) if name == "rmse" else v


def aggregate(scores: dict[str, np.ndarray], mask: np.ndarray, var_names: list[str],
              raw_abs_err: np.ndarray | None = None, raw_sq_err: np.ndarray | None = None
              ) -> pd.DataFrame:
    """Masked means -> long DataFrame with columns variable, horizon, metric, value, n.

    Rows: per (variable, horizon='all'), per (variable='all_micro', horizon=h),
    overall micro (all observed entries) and macro (mean over variables).
    'rmse' is sqrt of masked mean squared error. *_raw metrics are in original units
    and only reported per variable (units differ across variables).
    """
    metric_src = {"mae": scores["abs_err"], "rmse": scores["sq_err"]}
    for k, v in scores.items():
        if k not in ("abs_err", "sq_err"):
            metric_src[k] = v
    m = mask.astype(np.float64)
    rows = []
    for name, arr in metric_src.items():
        a = np.where(m > 0, arr, 0.0)
        s_vh = a.sum(0)                  # [H, D]
        n_vh = m.sum(0)
        per_var = [_finalise(name, s_vh[:, d].sum(), n_vh[:, d].sum()) for d in range(m.shape[2])]
        for d, vname in enumerate(var_names):
            rows.append((vname, "all", name, per_var[d], n_vh[:, d].sum()))
        for h in range(m.shape[1]):
            rows.append(("all_micro", h + 1, name, _finalise(name, s_vh[h].sum(), n_vh[h].sum()),
                         n_vh[h].sum()))
        rows.append(("all_micro", "all", name, _finalise(name, s_vh.sum(), n_vh.sum()), n_vh.sum()))
        rows.append(("all_macro", "all", name, float(np.nanmean(per_var)), n_vh.sum()))
    for name, arr in (("mae_raw", raw_abs_err), ("rmse_raw", raw_sq_err)):
        if arr is None:
            continue
        a = np.where(m > 0, arr, 0.0)
        for d, vname in enumerate(var_names):
            rows.append((vname, "all", name,
                         _finalise(name.replace("_raw", ""), a[..., d].sum(), m[..., d].sum()),
                         m[..., d].sum()))
    return pd.DataFrame(rows, columns=["variable", "horizon", "metric", "value", "n"])
