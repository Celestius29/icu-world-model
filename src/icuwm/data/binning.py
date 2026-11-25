"""Hourly binning of cleaned long-format observations into dense tensors."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .variables import STATIC_PARAMS, TIME_VARYING, VAR_INDEX

N_HOURS = 48
SUM_VARS = ["Urine"]      # volume per interval -> sum within the hour
MAX_VARS = ["MechVent"]   # indicator -> max within the hour


def bin_hourly(long: pd.DataFrame, record_ids: np.ndarray, n_hours: int = N_HOURS):
    """Bin observations into [N, T, D] arrays.

    Hour index = floor(minute / 60), clipped to n_hours-1 (so 48:00 -> bin 47).
    Within an hour: mean, except Urine (sum) and MechVent (max).
    Returns (values float32 with 0 where missing, mask float32 in {0,1}).
    """
    n, d = len(record_ids), len(TIME_VARYING)
    values = np.zeros((n, n_hours, d), dtype=np.float32)
    mask = np.zeros((n, n_hours, d), dtype=np.float32)
    rec_pos = pd.Series(np.arange(n), index=record_ids)
    df = long[long["record_id"].isin(rec_pos.index)]
    if df.empty:
        return values, mask
    df = pd.DataFrame({
        "r": rec_pos.loc[df["record_id"]].to_numpy(),
        "t": np.clip(df["minute"].to_numpy() // 60, 0, n_hours - 1),
        "v": df["param"].map(VAR_INDEX).to_numpy(),
        "x": df["value"].to_numpy(),
    })
    agg = df.groupby(["r", "t", "v"])["x"].agg(["mean", "sum", "max"]).reset_index()
    out = agg["mean"].to_numpy()
    for name, col in [(SUM_VARS, "sum"), (MAX_VARS, "max")]:
        sel = agg["v"].isin([VAR_INDEX[v] for v in name]).to_numpy()
        out[sel] = agg[col].to_numpy()[sel]
    r, t, v = agg["r"].to_numpy(), agg["t"].to_numpy(), agg["v"].to_numpy()
    values[r, t, v] = out
    mask[r, t, v] = 1.0
    return values, mask


def time_since_last_obs(mask: np.ndarray) -> np.ndarray:
    """Hours since the variable was last observed (GRU-D style), shape like mask.

    delta[t] = 0 if observed at t, else delta[t-1] + 1. Before the first observation
    delta[t] = t + 1 (as if last seen just before admission).
    """
    delta = np.zeros_like(mask, dtype=np.float32)
    prev = np.zeros(mask.shape[:1] + mask.shape[2:], dtype=np.float32)
    for t in range(mask.shape[1]):
        cur = np.where(mask[:, t] > 0, 0.0, prev + 1.0)
        delta[:, t] = cur
        prev = cur
    return delta


def static_arrays(static: pd.DataFrame, record_ids: np.ndarray):
    """Return (static_raw [N,5] with NaN->0, static_mask [N,5]) in STATIC_PARAMS order."""
    s = static.loc[record_ids, STATIC_PARAMS].to_numpy(dtype=np.float32)
    m = (~np.isnan(s)).astype(np.float32)
    return np.nan_to_num(s, nan=0.0), m
