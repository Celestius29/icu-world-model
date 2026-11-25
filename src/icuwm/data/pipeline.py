"""End-to-end preprocessing: raw files -> cleaned, binned, split, normalised .npz cache."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .binning import bin_hourly, static_arrays, time_since_last_obs
from .cleaning import clean_static, clean_timeseries
from .normalize import Normalizer
from .parse import load_outcomes, parse_set
from .split import assert_disjoint, stratified_split


def load_set(root: Path, name: str, rules: dict):
    static, long = parse_set(root / f"set-{name}")
    static, log_s = clean_static(static, rules["static"])
    long, log_t = clean_timeseries(long, rules["time_varying"])
    outcomes = load_outcomes(root / f"Outcomes-{name}.txt")
    diff = set(static.index) ^ set(outcomes.index)
    if diff:
        raise ValueError(f"set-{name}: {len(diff)} RecordIDs differ between data and outcomes")
    log = pd.DataFrame(log_s + log_t)
    if len(log):
        log.insert(0, "set", name)
    return static, long, outcomes, log


def build_arrays(static, long, outcomes, ids):
    values_raw, mask = bin_hourly(long, ids)
    static_raw, static_mask = static_arrays(static, ids)
    o = outcomes.loc[ids]
    return {
        "record_id": ids.astype(np.int64),
        "values_raw": values_raw, "mask": mask, "delta": time_since_last_obs(mask),
        "static_raw": static_raw, "static_mask": static_mask,
        "y_death": o["In-hospital_death"].to_numpy(np.int64),
        "saps": o["SAPS-I"].to_numpy(np.float32),
        "sofa": o["SOFA"].to_numpy(np.float32),
        "los": o["Length_of_stay"].to_numpy(np.float32),
    }


def run(cfg: dict) -> dict:
    root, out = Path(cfg["data_root"]), Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rules = yaml.safe_load(open(cfg["cleaning"]))

    sa, la, oa, log_a = load_set(root, "a", rules)
    sb, lb, ob, log_b = load_set(root, "b", rules)
    ids_a = sa.index.to_numpy()
    tr_ids, va_ids = stratified_split(ids_a, oa.loc[ids_a, "In-hospital_death"].to_numpy(),
                                      cfg["val_frac"], cfg["seed"])
    te_ids = sb.index.to_numpy()
    splits = {"train": tr_ids, "val": va_ids, "test": te_ids}
    assert_disjoint(splits)

    arrays = {"train": build_arrays(sa, la, oa, tr_ids),
              "val": build_arrays(sa, la, oa, va_ids),
              "test": build_arrays(sb, lb, ob, te_ids)}

    tr = arrays["train"]  # normalisation is fitted on train only
    norm = Normalizer(cfg["log_vars"]).fit(tr["values_raw"], tr["mask"],
                                           tr["static_raw"], tr["static_mask"])
    for a in arrays.values():
        a["values"] = norm.transform(a["values_raw"], a["mask"])
        a["static"] = norm.static_features(a["static_raw"], a["static_mask"])

    for name, a in arrays.items():
        np.savez_compressed(out / f"{name}.npz", **a)
    json.dump({k: v.tolist() for k, v in splits.items()}, open(out / "splits.json", "w"))
    json.dump(norm.to_dict(), open(out / "norm_stats.json", "w"), indent=1)
    pd.concat([log_a, log_b], ignore_index=True).to_csv(out / "cleaning_log.csv", index=False)
    return arrays
