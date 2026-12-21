"""Ablations of the memory RSSM (Phase 3a): macro metrics with seed spread and paired
patient-bootstrap differences against the main model, on the same seeds.

Usage:  python scripts/ablation_analysis.py [--results results] [--n-boot 1000]
Reads   results/store/*.npz, results/metrics/*.json, runs/<model>/seed<k>/summary.json
Writes  results/analysis/ablations.json

Fixed before looking at the ablation results:
* Seeds 0-2 for every variant, including the main model (rssm) and the latent-only RSSM,
  so that all rows of the table average the same seeds.
* Metrics: macro MAE, NLL, CRPS over the 36 targets and macro MAE over the same eight
  sparse labs as in scripts/paper_analysis.py.
* Paired differences = variant minus main model, on identical patient resamples
  (bootstrap seed 0), test split only. Validation numbers are reported for reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from icuwm.data.variables import TARGET_VARS
from icuwm.eval.bootstrap import METRICS, macro, patient_sums, replicate_weights
from icuwm.utils.io import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [0, 1, 2]
VARIANTS = ["rssm", "abl_no_open", "abl_input_only", "rssm_latent"]
SPARSE = ["Creatinine", "Platelets", "BUN", "ALP", "ALT", "AST", "Bilirubin", "Albumin"]
NAME = {"abs_err": "mae", "nll": "nll", "crps": "crps"}


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def per_seed_macros(res: Path, model: str, split: str, sparse_idx):
    """Macro metrics for each seed separately (for mean +- std over seeds)."""
    out = {k: [] for k in ["mae", "nll", "crps", "sparse_mae"]}
    for s in SEEDS:
        S, C, _ = patient_sums(res, model, [s], split)
        for k in METRICS:
            out[NAME[k]].append(float(macro(S[k], C)[0]))
        out["sparse_mae"].append(float(macro(S["abs_err"], C, None, sparse_idx)[0]))
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "per_seed": v}
            for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    res = ROOT / args.results
    sparse_idx = [TARGET_VARS.index(v) for v in SPARSE]

    out = {"seeds": SEEDS, "n_boot": args.n_boot, "sparse_labs": SPARSE, "variants": {},
           "paired_vs_rssm_test": {}}
    for m in VARIANTS:
        logs = [pd.read_csv(ROOT / args.runs_root / m / f"seed{s}" / "train_log.csv") for s in SEEDS]
        out["variants"][m] = {
            "best_epoch": [json.load(open(ROOT / args.runs_root / m / f"seed{s}" / "summary.json"))["best_epoch"]
                           for s in SEEDS],
            # validation forecast NLL (the early-stopping score) over training, per seed
            "val_curve": [{"n_epochs": int(len(d)), "first": float(d.val_score.iloc[0]),
                           "best": float(d.val_score.min()), "last": float(d.val_score.iloc[-1])} for d in logs],
            "val": per_seed_macros(res, m, "val", sparse_idx),
            "test": per_seed_macros(res, m, "test", sparse_idx),
        }
        print(m, "best epochs", out["variants"][m]["best_epoch"],
              {k: round(v["mean"], 3) for k, v in out["variants"][m]["test"].items()})

    sums = {m: patient_sums(res, m, SEEDS, "test") for m in VARIANTS}
    n = sums["rssm"][1].shape[0]
    w = replicate_weights(n, args.n_boot, seed=0)
    reps = {}
    for m, (S, C, _) in sums.items():
        for k in METRICS:
            reps[(m, NAME[k])] = (macro(S[k], C)[0], macro(S[k], C, w))
        reps[(m, "sparse_mae")] = (macro(S["abs_err"], C, None, sparse_idx)[0],
                                   macro(S["abs_err"], C, w, sparse_idx))
    for m in VARIANTS[1:]:
        out["paired_vs_rssm_test"][m] = {}
        for k in ["mae", "nll", "crps", "sparse_mae"]:
            (p_v, r_v), (p_r, r_r) = reps[(m, k)], reps[("rssm", k)]
            d = r_v - r_r
            out["paired_vs_rssm_test"][m][k] = {"diff": float(p_v - p_r), "ci95": ci(d),
                                               "frac_variant_worse": float((d > 0).mean())}
        print(m, "minus rssm:", {k: round(v["diff"], 3) for k, v in out["paired_vs_rssm_test"][m].items()})

    (res / "analysis").mkdir(parents=True, exist_ok=True)
    atomic_write_json(res / "analysis" / "ablations.json", out)
    print("wrote", res / "analysis" / "ablations.json")


if __name__ == "__main__":
    main()
