"""Normalisation fitted on the training split only.

Time-varying: x -> log1p(x) for heavy-tailed variables, then z-score using the mean/std
of *observed* training entries. MechVent (indicator) is left untransformed.
Static: Age/Height/Weight z-scored, Gender in {0,1}, ICUType one-hot, plus missing flags.
"""
from __future__ import annotations

import numpy as np

from .variables import NON_TARGET, STATIC_PARAMS, TIME_VARYING

STATIC_FEATURE_NAMES = ["Age_z", "Gender", "Height_z", "Weight_z",
                        "ICU1", "ICU2", "ICU3", "ICU4",
                        "Age_obs", "Gender_obs", "Height_obs", "Weight_obs"]


class Normalizer:
    def __init__(self, log_vars: list[str]):
        self.log_vars = list(log_vars)
        self.log_mask = np.array([v in self.log_vars for v in TIME_VARYING])
        self.mean = None
        self.std = None
        self.static_mean = None
        self.static_std = None

    # ---- time-varying ---------------------------------------------------------
    def _fwd(self, x):
        x = np.array(x, dtype=np.float64, copy=True)
        x[..., self.log_mask] = np.log1p(np.maximum(x[..., self.log_mask], 0.0))
        return x

    def fit(self, values_raw, mask, static_raw, static_mask):
        x = self._fwd(values_raw)
        d = len(TIME_VARYING)
        self.mean, self.std = np.zeros(d, np.float32), np.ones(d, np.float32)
        for j, v in enumerate(TIME_VARYING):
            if v in NON_TARGET:
                continue
            obs = x[..., j][mask[..., j] > 0]
            if obs.size < 2:  # unobserved in train -> identity transform
                continue
            self.mean[j] = obs.mean()
            self.std[j] = max(obs.std(), 1e-6)
        self.static_mean, self.static_std = {}, {}
        for p in ["Age", "Height", "Weight"]:
            k = STATIC_PARAMS.index(p)
            obs = static_raw[static_mask[:, k] > 0, k]
            self.static_mean[p] = float(obs.mean())
            self.static_std[p] = float(max(obs.std(), 1e-6))
        return self

    def transform(self, values_raw, mask):
        return ((self._fwd(values_raw) - self.mean) / self.std * mask).astype(np.float32)

    def inverse(self, z):
        """Map normalised values (any leading shape, last dim = 37) back to raw units."""
        x = np.asarray(z, dtype=np.float64) * self.std + self.mean
        x[..., self.log_mask] = np.expm1(x[..., self.log_mask])
        return x

    # ---- static -----------------------------------------------------------------
    def static_features(self, static_raw, static_mask):
        n = len(static_raw)
        f = np.zeros((n, len(STATIC_FEATURE_NAMES)), np.float32)
        col = {p: STATIC_PARAMS.index(p) for p in STATIC_PARAMS}
        for i, p in [(0, "Age"), (2, "Height"), (3, "Weight")]:
            k = col[p]
            f[:, i] = (static_raw[:, k] - self.static_mean[p]) / self.static_std[p] * static_mask[:, k]
        f[:, 1] = static_raw[:, col["Gender"]] * static_mask[:, col["Gender"]]
        icu = static_raw[:, col["ICUType"]].astype(int)
        for c in range(4):
            f[:, 4 + c] = (icu == c + 1) & (static_mask[:, col["ICUType"]] > 0)
        for i, p in enumerate(["Age", "Gender", "Height", "Weight"]):
            f[:, 8 + i] = static_mask[:, col[p]]
        return f

    # ---- io ---------------------------------------------------------------------
    def to_dict(self):
        return {"variables": TIME_VARYING, "log_vars": self.log_vars,
                "mean": self.mean.tolist(), "std": self.std.tolist(),
                "static_mean": self.static_mean, "static_std": self.static_std,
                "static_feature_names": STATIC_FEATURE_NAMES}

    @classmethod
    def from_dict(cls, d):
        n = cls(d["log_vars"])
        n.mean = np.array(d["mean"], np.float32)
        n.std = np.array(d["std"], np.float32)
        n.static_mean, n.static_std = d["static_mean"], d["static_std"]
        return n
