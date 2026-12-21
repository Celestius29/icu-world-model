"""Facts about the cohort and cleaning that the paper quotes, computed from the data.

Usage:  python scripts/data_facts.py
Reads   data/processed/{train,val,test}.npz, data/processed/cleaning_log.csv,
        set-a/*.txt and set-b/*.txt (raw extremes of pH and Temp),
        runs/<model>/seed0/{summary.json,train_log.csv} (parameter counts, epoch time)
Writes  results/analysis/data_facts.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from icuwm.data.dataset import load_split
from icuwm.data.variables import TIME_VARYING
from icuwm.utils.io import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]


def raw_extremes():
    vals = {"pH": [], "Temp": []}
    for s in ("set-a", "set-b"):
        for f in sorted((ROOT / s).glob("*.txt")):
            df = pd.read_csv(f, dtype={"Time": str, "Parameter": str, "Value": float})
            for p in vals:
                vals[p].append(df.loc[df.Parameter == p, "Value"].to_numpy())
    ph, temp = np.concatenate(vals["pH"]), np.concatenate(vals["Temp"])
    return {"ph_raw_max": float(ph.max()), "ph_n_above_14": int((ph > 14).sum()),
            "ph_n_total": int(len(ph)), "temp_raw_min": float(temp.min())}


def main():
    proc = ROOT / "data" / "processed"
    sp = {s: load_split(proc, s) for s in ("train", "val", "test")}
    m = np.concatenate([sp[s]["mask"] for s in sp])                    # [N, 48, 37]
    y = np.concatenate([sp[s]["y_death"] for s in sp])
    miss = 1 - m.mean((0, 1))
    log = pd.read_csv(proc / "cleaning_log.csv")
    ts = log[log.scope == "time_varying"]
    facts = {
        "n_stays": int(len(y)), "n_train": len(sp["train"]["y_death"]), "n_val": len(sp["val"]["y_death"]),
        "n_test": len(sp["test"]["y_death"]), "mortality_rate": float(y.mean()),
        "missing_frac_all": float(1 - m.mean()),
        "missing_frac": {v: float(miss[j]) for j, v in enumerate(TIME_VARYING)},
        "ph_removed_out_of_range": int(ts[(ts.variable == "pH") & ts.rule.str.startswith("out_of_range")].n_removed.sum()),
        "temp_removed_out_of_range": int(ts[(ts.variable == "Temp") & ts.rule.str.startswith("out_of_range")].n_removed.sum()),
        **raw_extremes(),
        # model sizes and RSSM epoch time, so the paper assets need nothing from runs/
        "params": {m: json.load(open(ROOT / "runs" / m / "seed0" / "summary.json"))["params"]
                   for m in ("gru", "grud", "transformer", "mtan", "deepar", "rssm")},
        "rssm_epoch_sec": float(pd.read_csv(ROOT / "runs" / "rssm" / "seed0" / "train_log.csv")["sec"].mean()),
    }
    atomic_write_json(ROOT / "results" / "analysis" / "data_facts.json", facts)
    print({k: v for k, v in facts.items() if k != "missing_frac"})
    print("HR", facts["missing_frac"]["HR"], "Cholesterol", facts["missing_frac"]["Cholesterol"])


if __name__ == "__main__":
    main()
