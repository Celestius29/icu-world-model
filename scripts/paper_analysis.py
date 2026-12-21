"""Analyses for the paper that need per-cell scores: patient-level bootstrap CIs, paired
differences, per-variable observation counts, and errors grouped by context-window trend.

Usage:  python scripts/paper_analysis.py [--results results] [--n-boot 1000]
Reads   results/store/*.npz, results/metrics/*.json, results/summary/summary_val.csv,
        data/processed/{val,test}.npz (trend groups only)
Writes  results/analysis/paper_analysis.json

Choices fixed before looking at test results:
* The baseline used for paired differences is, per metric, the non-RSSM model with the
  best macro value on validation.
* Trend groups: per (patient, variable) with >= 4 observations in hours 0-23, the OLS
  slope of the normalised values over the context. The thresholds are the per-variable
  tertiles of that slope on the validation set (falling / stable / rising). Variables
  enter only if at least 100 validation and 100 test patients qualify.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from icuwm.data.dataset import forecast_targets, load_split
from icuwm.data.variables import TARGET_INDEX, TARGET_VARS
from icuwm.eval.bootstrap import METRICS, macro, patient_sums, replicate_weights
from icuwm.eval.predstore import load_store, store_path
from icuwm.utils.io import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["locf", "gru", "gru_ens", "grud", "transformer", "transformer_ens", "mtan", "deepar",
          "rssm_latent", "rssm"]
BASELINES = ["locf", "gru", "gru_ens", "grud", "transformer", "transformer_ens", "mtan", "deepar"]
SPARSE = ["Creatinine", "Platelets", "BUN", "ALP", "ALT", "AST", "Bilirubin", "Albumin"]
TREND_MODELS = ["locf", "transformer_ens", "mtan", "deepar", "rssm"]
NAME = {"abs_err": "mae", "nll": "nll", "crps": "crps"}


def seeds_of(res: Path, model: str, split: str = "test") -> list[int]:
    return sorted(int(f.stem.split("_seed")[1].split("_")[0])
                  for f in (res / "metrics").glob(f"{model}_seed*_{split}.json"))


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def bootstrap(res: Path, n_boot: int):
    sums = {m: patient_sums(res, m, seeds_of(res, m)) for m in MODELS}
    n = next(iter(sums.values()))[1].shape[0]
    w = replicate_weights(n, n_boot, seed=0)
    sparse_idx = [TARGET_VARS.index(v) for v in SPARSE]
    val = pd.read_csv(res / "summary" / "summary_val.csv")
    vmac = val[(val.average == "all_macro") & val.model.isin(BASELINES)].set_index("model")
    best_on_val = {NAME[k]: str(vmac[f"{NAME[k]}_mean"].idxmin()) for k in METRICS}
    out = {"n_boot": n_boot, "n_patients": int(n), "seeds": {m: seeds_of(res, m) for m in MODELS},
           "best_baseline_on_val": best_on_val, "models": {}, "paired_vs_rssm": {}}
    reps = {}
    for m, (S, C, _) in sums.items():
        out["models"][m] = {}
        for k in METRICS:
            point, r = float(macro(S[k], C)[0]), macro(S[k], C, w)
            reps[(m, k)] = r
            out["models"][m][NAME[k]] = {"point": point, "ci95": ci(r)}
        r = macro(S["abs_err"], C, w, sparse_idx)
        reps[(m, "sparse_mae")] = r
        out["models"][m]["sparse_mae"] = {"point": float(macro(S["abs_err"], C, None, sparse_idx)[0]),
                                          "ci95": ci(r)}
    for b in BASELINES + ["rssm_latent"]:
        out["paired_vs_rssm"][b] = {}
        for k in list(METRICS) + ["sparse_mae"]:
            key = NAME.get(k, k)
            d = reps[("rssm", k)] - reps[(b, k)]
            pt = out["models"]["rssm"][key]["point"] - out["models"][b][key]["point"]
            out["paired_vs_rssm"][b][key] = {"diff": pt, "ci95": ci(d), "frac_rssm_better": float((d < 0).mean())}
    C = sums["rssm"][1]
    out["counts"] = {v: {"n_obs_cells": int(C[:, j].sum()), "n_patients": int((C[:, j] > 0).sum()),
                         "frac_cells": float(C[:, j].sum() / (n * 24))} for j, v in enumerate(TARGET_VARS)}
    return out


def context_slopes(d: dict, c: int, min_obs: int = 4):
    x = d["values"][:, :c][..., TARGET_INDEX].astype(np.float64)
    m = d["mask"][:, :c][..., TARGET_INDEX].astype(np.float64)
    t = np.arange(c, dtype=np.float64)[None, :, None]
    n = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tb = (m * t).sum(1) / n
        xb = (m * x).sum(1) / n
        num = (m * (t - tb[:, None]) * (x - xb[:, None])).sum(1)
        den = (m * (t - tb[:, None]) ** 2).sum(1)
        slope = np.where((n >= min_obs) & (den > 0), num / den, np.nan)
    idx = np.where(m > 0, np.arange(c)[None, :, None], -1).max(1)
    last = np.take_along_axis(x, np.maximum(idx, 0)[:, None, :], 1)[:, 0]
    return slope, last  # [N, D]: slope in normalised units per hour (nan if < min_obs)


def trends(res: Path, data_cfg: str):
    dcfg = yaml.safe_load(open(ROOT / data_cfg))
    c, proc = dcfg["context_hours"], ROOT / dcfg["out_dir"]
    sv, _ = context_slopes(load_split(proc, "val"), c)
    te = load_split(proc, "test")
    st_, last = context_slopes(te, c)
    y, mk, _ = forecast_targets(te, c)
    groups = np.full(st_.shape, -1)
    used, thresholds = [], {}
    for j, v in enumerate(TARGET_VARS):
        okv, okt = ~np.isnan(sv[:, j]), ~np.isnan(st_[:, j])
        if okv.sum() < 100 or okt.sum() < 100:
            continue
        lo, hi = np.percentile(sv[okv, j], [100 / 3, 200 / 3])
        thresholds[v] = [float(lo), float(hi)]
        g = np.where(st_[:, j] <= lo, 0, np.where(st_[:, j] >= hi, 2, 1))
        groups[:, j] = np.where(okt, g, -1)
        used.append(j)
    # per-cell residuals y - mean, averaged over seeds, for each model
    resid = {}
    for m in TREND_MODELS:
        acc = None
        seeds = seeds_of(res, m)
        for s in seeds:
            stv = load_store(store_path(res, m, s, "test"), components=False)
            r = y - stv.mean.astype(np.float64)
            acc = r if acc is None else acc + r
        resid[m] = acc / len(seeds)
    names = ["falling", "stable", "rising"]
    out = {"variables": [TARGET_VARS[j] for j in used], "thresholds_from_val": thresholds,
           "groups": {}}
    obs = mk > 0
    for gi, gname in enumerate(names):
        rec = {"n_patient_variable_pairs": int(sum((groups[:, j] == gi).sum() for j in used)),
               "future_change_from_last": None, "models": {}}
        chg = []
        for j in used:
            sel = obs[:, :, j] & (groups[:, j] == gi)[:, None]
            if sel.any():
                chg.append((y[:, :, j] - last[:, None, j])[sel].mean())
        rec["future_change_from_last"] = float(np.mean(chg))
        for m in TREND_MODELS:
            mae, bias = [], []
            for j in used:
                sel = obs[:, :, j] & (groups[:, j] == gi)[:, None]
                if sel.any():
                    r = resid[m][:, :, j][sel]
                    mae.append(np.abs(r).mean())
                    bias.append(r.mean())
            rec["models"][m] = {"mae": float(np.mean(mae)), "mean_residual": float(np.mean(bias))}
        out["groups"][gname] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    res = ROOT / args.results
    out = {"bootstrap": bootstrap(res, args.n_boot), "trends": trends(res, args.data)}
    atomic_write_json(res / "analysis" / "paper_analysis.json", out)
    b = out["bootstrap"]
    print("best baseline on val:", b["best_baseline_on_val"])
    for m, r in b["models"].items():
        print(f"{m:16s}", "  ".join(f"{k}={v['point']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}]"
                                    for k, v in r.items()))
    for g, r in out["trends"]["groups"].items():
        print(g, r["n_patient_variable_pairs"], f"chg={r['future_change_from_last']:+.3f}",
              {m: (round(v['mae'], 3), round(v['mean_residual'], 3)) for m, v in r["models"].items()})
    print("trend variables:", out["trends"]["variables"])


if __name__ == "__main__":
    main()
