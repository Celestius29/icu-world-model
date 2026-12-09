"""Scores from a prediction store, on observed cells only (flat arrays).

Definitions are the same as eval/metrics.py: MAE/RMSE of the predictive mean, Gaussian
NLL and closed-form CRPS for Gaussian forecasts; for mixtures exact mixture NLL,
moment-matched Gaussian NLL, sample CRPS (n_per_comp draws per component) and central
50%/90% coverage from sample quantiles. Aggregation reproduces metrics.aggregate rows.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

from .metrics import LEVELS, gaussian_crps, gaussian_nll, sample_crps
from .predstore import Store

SCORE_KEYS = ["abs_err", "sq_err", "nll", "crps"] + [f"cover{int(p * 100)}" for p in LEVELS]


def flat_scores(st: Store, n_per_comp: int = 4, seed: int = 0, chunk: int = 20000
                ) -> dict[str, np.ndarray]:
    """Per observed cell scores, each [n_obs] float64."""
    y = st.y.astype(np.float64)
    mu = st.mean.reshape(-1)[st.cell_idx].astype(np.float64)
    var = st.var.reshape(-1)[st.cell_idx].astype(np.float64)
    out = {"abs_err": np.abs(y - mu), "sq_err": (y - mu) ** 2}
    if not st.is_mixture:
        sd = np.sqrt(var)
        out["nll"] = gaussian_nll(y, mu, var)
        out["crps"] = gaussian_crps(y, mu, sd)
        for p in LEVELS:
            z = norm.ppf(0.5 + p / 2)
            out[f"cover{int(p * 100)}"] = (np.abs(y - mu) <= z * sd).astype(np.float64)
        return out
    rng = np.random.default_rng(seed)
    n = len(y)
    out["nll_gauss"] = gaussian_nll(y, mu, var)
    for k in ["nll", "crps"] + [f"cover{int(p * 100)}" for p in LEVELS]:
        out[k] = np.empty(n)
    s = st.comp_mean.shape[0]
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        cm = st.comp_mean[:, sl].astype(np.float64)
        cv = st.comp_var[:, sl].astype(np.float64)
        yy = y[sl]
        ll = -gaussian_nll(yy[None], cm, cv)
        out["nll"][sl] = -(logsumexp(ll, axis=0) - math.log(s))
        eps = rng.standard_normal((n_per_comp,) + cm.shape, dtype=np.float32)
        x = (cm[None] + np.sqrt(cv)[None] * eps).reshape(-1, cm.shape[1])
        out["crps"][sl] = sample_crps(yy, x)
        for p in LEVELS:
            lo, hi = np.quantile(x, [0.5 - p / 2, 0.5 + p / 2], axis=0)
            out[f"cover{int(p * 100)}"][sl] = ((yy >= lo) & (yy <= hi)).astype(np.float64)
    return out


def _fin(name: str, s, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return np.sqrt(v) if name == "rmse" else v


def aggregate_flat(scores: dict[str, np.ndarray], var_idx: np.ndarray, hour_idx: np.ndarray,
                   var_names: list[str], n_hours: int,
                   raw_abs_err: np.ndarray | None = None, raw_sq_err: np.ndarray | None = None
                   ) -> pd.DataFrame:
    """Same rows as metrics.aggregate, computed from flat per-cell arrays."""
    d = len(var_names)
    src = {"mae": scores["abs_err"], "rmse": scores["sq_err"]}
    src.update({k: v for k, v in scores.items() if k not in ("abs_err", "sq_err")})
    n_v = np.bincount(var_idx, minlength=d).astype(np.float64)
    n_h = np.bincount(hour_idx, minlength=n_hours).astype(np.float64)
    n_all = float(len(var_idx))
    rows = []
    for name, a in src.items():
        per_var = _fin(name, np.bincount(var_idx, a, minlength=d), n_v)
        for j, vname in enumerate(var_names):
            rows.append((vname, "all", name, float(per_var[j]), n_v[j]))
        per_h = _fin(name, np.bincount(hour_idx, a, minlength=n_hours), n_h)
        for h in range(n_hours):
            rows.append(("all_micro", h + 1, name, float(per_h[h]), n_h[h]))
        rows.append(("all_micro", "all", name, float(_fin(name, a.sum(), n_all)), n_all))
        rows.append(("all_macro", "all", name, float(np.nanmean(per_var)), n_all))
    for name, a in (("mae_raw", raw_abs_err), ("rmse_raw", raw_sq_err)):
        if a is None:
            continue
        per_var = _fin(name.replace("_raw", ""), np.bincount(var_idx, a, minlength=d), n_v)
        for j, vname in enumerate(var_names):
            rows.append((vname, "all", name, float(per_var[j]), n_v[j]))
    return pd.DataFrame(rows, columns=["variable", "horizon", "metric", "value", "n"])


def score_store(st: Store, norm_stats, n_per_comp: int = 4, seed: int = 0) -> pd.DataFrame:
    """Store -> long metrics DataFrame (variable, horizon, metric, value, n)."""
    from ..data.variables import TARGET_VARS
    from .forecast import to_raw_units
    _, hour_idx, var_idx = st.cell_coords()
    sc = flat_scores(st, n_per_comp=n_per_comp, seed=seed)
    pred_raw = to_raw_units(st.mean.astype(np.float64), norm_stats).reshape(-1)[st.cell_idx]
    err = pred_raw - st.y_raw.astype(np.float64)
    return aggregate_flat(sc, var_idx, hour_idx, TARGET_VARS, st.shape[1],
                          raw_abs_err=np.abs(err), raw_sq_err=err ** 2)
