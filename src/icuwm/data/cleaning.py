"""Rule-based cleaning: invalid values -> missing. Rules live in configs/cleaning.yaml."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .variables import STATIC_PARAMS, TIME_VARYING


def _log(log: list, scope: str, var: str, rule: str, n: int) -> None:
    if n:
        log.append({"scope": scope, "variable": var, "rule": rule, "n_removed": int(n)})


def clean_static(static: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, list]:
    """Return a cleaned copy (invalid -> NaN) and a log of removals."""
    out, log = static.copy(), []
    code = rules["missing_code"]
    for p in STATIC_PARAMS:
        bad = out[p] == code
        _log(log, "static", p, f"missing_code({code})", bad.sum())
        out.loc[bad, p] = np.nan
        lo, hi = rules["valid_range"][p]
        bad = out[p].notna() & ((out[p] < lo) | (out[p] > hi))
        _log(log, "static", p, f"out_of_range[{lo},{hi}]", bad.sum())
        out.loc[bad, p] = np.nan
    return out, log


def clean_timeseries(long: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, list]:
    """Drop invalid rows from the long table (missing == absent row). Returns (clean, log)."""
    keep = pd.Series(True, index=long.index)
    log = []
    code = rules["missing_code"]
    bad = long["value"] == code
    for p, n in long.loc[bad, "param"].value_counts().items():
        _log(log, "time_varying", p, f"missing_code({code})", n)
    keep &= ~bad
    zero_vars = set(rules["zero_to_missing"])
    bad = keep & long["param"].isin(zero_vars) & (long["value"] == 0)
    for p, n in long.loc[bad, "param"].value_counts().items():
        _log(log, "time_varying", p, "zero_to_missing", n)
    keep &= ~bad
    for p in TIME_VARYING:
        lo, hi = rules["valid_range"][p]
        bad = keep & (long["param"] == p) & ((long["value"] < lo) | (long["value"] > hi))
        _log(log, "time_varying", p, f"out_of_range[{lo},{hi}]", bad.sum())
        keep &= ~bad
    bad = keep & long["value"].isna()
    _log(log, "time_varying", "*", "nan_value", bad.sum())
    keep &= ~bad
    return long[keep].reset_index(drop=True), log
