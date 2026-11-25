"""Non-learned forecasting baselines with fitted predictive variances.

Both operate in normalised space on the 36 target variables and return a Gaussian
Forecast so that NLL / CRPS / coverage are defined for them as for the neural models.
"""
from __future__ import annotations

import numpy as np

from ..data.dataset import forecast_targets
from ..data.variables import TARGET_INDEX
from ..eval.metrics import Forecast

_EPS = 1e-4


def _masked_mean_var(y, m, axis):
    n = np.maximum(m.sum(axis), 1)
    mu = (y * m).sum(axis) / n
    var = (((y - np.expand_dims(mu, axis)) ** 2) * m).sum(axis) / n
    return mu, np.maximum(var, _EPS)


class MeanBaseline:
    """Predicts the per-variable mean of observed train targets (hours 25-48)."""

    def __init__(self, context_hours: int = 24):
        self.c = context_hours

    def fit(self, train: dict):
        y, m, _ = forecast_targets(train, self.c)
        self.mu, self.var = _masked_mean_var(y, m, axis=(0, 1))
        return self

    def predict(self, d: dict) -> Forecast:
        n, h = len(d["values"]), d["values"].shape[1] - self.c
        shape = (n, h, len(self.mu))
        return Forecast(np.broadcast_to(self.mu, shape).copy(), np.broadcast_to(self.var, shape).copy())


def last_observation(d: dict, context_hours: int):
    """Last observed value in the context window per (patient, target var), and availability."""
    x = d["values"][:, :context_hours, TARGET_INDEX]
    m = d["mask"][:, :context_hours, TARGET_INDEX] > 0
    t_idx = np.where(m, np.arange(context_hours)[None, :, None], -1).max(1)  # [N, D]
    has = t_idx >= 0
    last = np.take_along_axis(x, np.maximum(t_idx, 0)[:, None, :], axis=1)[:, 0]
    return np.where(has, last, 0.0), has


class LOCFBaseline:
    """Carries the last context observation forward; falls back to the train mean.

    Variance: per (horizon, variable) mean squared residual on train for patients with a
    context observation (shrunk toward the per-variable pooled variance with pseudo-count
    ``shrink``); the Mean-baseline variance for the fallback case.
    """

    def __init__(self, context_hours: int = 24, shrink: float = 30.0):
        self.c = context_hours
        self.shrink = shrink

    def _point(self, d):
        last, has = last_observation(d, self.c)
        point = np.where(has, last, self.mean.mu[None])
        h = d["values"].shape[1] - self.c
        return np.repeat(point[:, None], h, 1), np.repeat(has[:, None], h, 1)

    def fit(self, train: dict):
        self.mean = MeanBaseline(self.c).fit(train)
        y, m, _ = forecast_targets(train, self.c)
        point, has = self._point(train)
        mm = m * has
        sq = ((y - point) ** 2) * mm
        n_hd = mm.sum(0)                                              # [H, D]
        var_d = sq.sum((0, 1)) / np.maximum(n_hd.sum(0), 1)           # pooled over horizons
        # shrink sparse per-horizon estimates toward the pooled variance (pseudo-count k);
        # without this, rare labs (TroponinI, Cholesterol) get near-zero variances.
        k = self.shrink
        self.var = np.maximum((sq.sum(0) + k * var_d) / (n_hd + k), _EPS)
        return self

    def predict(self, d: dict) -> Forecast:
        point, has = self._point(d)
        var = np.where(has, self.var[None], self.mean.var[None, None])
        return Forecast(point, var)


BASELINES = {"locf": LOCFBaseline, "mean": MeanBaseline}
