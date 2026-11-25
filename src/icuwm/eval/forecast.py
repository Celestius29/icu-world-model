"""Turn a Forecast on a split into a long metrics DataFrame (normalised + original units)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.dataset import forecast_targets
from ..data.normalize import Normalizer
from ..data.variables import TARGET_INDEX, TARGET_VARS, TIME_VARYING
from .metrics import Forecast, aggregate, elementwise_scores


def to_raw_units(z: np.ndarray, norm: Normalizer) -> np.ndarray:
    """Inverse-transform target-variable arrays [..., 36] to original units."""
    full = np.zeros(z.shape[:-1] + (len(TIME_VARYING),), dtype=np.float64)
    full[..., TARGET_INDEX] = z
    return norm.inverse(full)[..., TARGET_INDEX]


def evaluate_forecast(fc: Forecast, d: dict, norm: Normalizer, context_hours: int = 24,
                      seed: int = 0) -> tuple[pd.DataFrame, dict]:
    y, m, y_raw = forecast_targets(d, context_hours)
    scores = elementwise_scores(y.astype(np.float64), fc, seed=seed)
    # point forecast in original units: inverse transform of the predictive mean
    pred_raw = to_raw_units(fc.mean, norm)
    df = aggregate(scores, m, TARGET_VARS,
                   raw_abs_err=np.abs(pred_raw - y_raw), raw_sq_err=(pred_raw - y_raw) ** 2)
    return df, scores
