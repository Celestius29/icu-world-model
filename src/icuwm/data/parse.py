"""Parse raw PhysioNet 2012 patient files into a long table + static table.

Each file: header ``Time,Parameter,Value``; Time is ``HH:MM`` since ICU admission.
Static descriptors (RecordID, Age, Gender, Height, ICUType, Weight) appear at 00:00.
The *first* 00:00 row of each static parameter is treated as the static value;
every other row (including later Weight measurements and labs recorded at 00:00)
is a time-varying observation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .variables import STATIC_PARAMS, TIME_VARYING

_KNOWN = set(STATIC_PARAMS) | set(TIME_VARYING) | {"RecordID"}


def _to_minutes(t: pd.Series) -> np.ndarray:
    hm = t.str.split(":", expand=True).astype(int)
    return (hm[0] * 60 + hm[1]).to_numpy()


def parse_file(path: str | Path) -> tuple[int, dict, pd.DataFrame]:
    """Return (record_id, static_raw, timeseries) for one patient file.

    static_raw maps STATIC_PARAMS -> raw float (np.nan if row absent; -1 kept as-is,
    it is handled by cleaning). timeseries has columns minute, param, value.
    """
    df = pd.read_csv(path, dtype={"Time": str, "Parameter": str, "Value": float})
    df = df.dropna(subset=["Parameter"])
    unknown = set(df["Parameter"]) - _KNOWN
    if unknown:
        raise ValueError(f"{path}: unknown parameters {sorted(unknown)}")
    df["minute"] = _to_minutes(df["Time"])

    rid_rows = df[df["Parameter"] == "RecordID"]
    if len(rid_rows) == 0:
        raise ValueError(f"{path}: missing RecordID")
    record_id = int(rid_rows["Value"].iloc[0])

    at0 = (df["minute"] == 0) & df["Parameter"].isin(STATIC_PARAMS)
    first_static = df.index.isin(df[at0].drop_duplicates("Parameter").index)
    static_rows = df[first_static]
    static = {p: np.nan for p in STATIC_PARAMS}
    static.update(dict(zip(static_rows["Parameter"], static_rows["Value"])))

    ts = df[~first_static & df["Parameter"].isin(TIME_VARYING)]
    ts = ts[["minute", "Parameter", "Value"]].rename(columns={"Parameter": "param", "Value": "value"})
    return record_id, static, ts.reset_index(drop=True)


def parse_set(set_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all ``*.txt`` files in a directory.

    Returns (static_df indexed by RecordID, long_df with record_id, minute, param, value).
    """
    files = sorted(Path(set_dir).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no .txt files in {set_dir}")
    statics, longs = [], []
    for f in files:
        rid, static, ts = parse_file(f)
        statics.append({"RecordID": rid, **static})
        ts.insert(0, "record_id", rid)
        longs.append(ts)
    static_df = pd.DataFrame(statics).set_index("RecordID").sort_index()
    if static_df.index.duplicated().any():
        raise ValueError(f"duplicate RecordIDs in {set_dir}")
    return static_df, pd.concat(longs, ignore_index=True)


def load_outcomes(path: str | Path) -> pd.DataFrame:
    """Load Outcomes-{a,b}.txt indexed by RecordID. -1 in SAPS-I/SOFA/LOS -> NaN."""
    df = pd.read_csv(path).set_index("RecordID").sort_index()
    for c in ["SAPS-I", "SOFA", "Length_of_stay"]:
        df[c] = df[c].where(df[c] >= 0, np.nan)
    return df
