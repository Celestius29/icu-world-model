"""Aggregate per-run metric CSVs into results tables (mean ± std across seeds).

Writes:
  results/metrics_long.csv     all rows from results/metrics/*.csv
  results/summary.csv          headline metrics per model (macro + micro over 36 vars)
  results/by_horizon.csv       micro-averaged metrics per forecast hour
  results/by_variable.csv      per-variable metrics (normalised + original units)
  results/mortality.csv        mortality AUROC/AUPRC across seeds (if available)

Usage:  python scripts/make_table.py --split test
"""
import argparse
from pathlib import Path

import pandas as pd

from icuwm.utils.io import atomic_write_csv

HEADLINE = ["mae", "rmse", "nll", "crps", "cover50", "cover90"]
ORDER = ["mean", "locf", "gru", "gru_ens", "grud", "transformer", "transformer_ens", "mtan", "deepar",
         "rssm_latent", "rssm"]


def mean_std(df, keys):
    g = df.groupby(keys)["value"]
    out = g.agg(["mean", "std", "count"]).reset_index().rename(columns={"count": "n_seeds"})
    out["std"] = out["std"].fillna(0.0)
    return out


def _sort(df):
    rank = {m: i for i, m in enumerate(ORDER)}
    return df.sort_values(by="model", key=lambda s: s.map(lambda m: rank.get(m, 99)), kind="stable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    res = Path(args.results)
    files = sorted((res / "metrics").glob(f"*_{args.split}.csv"))
    if not files:
        raise SystemExit(f"no metric files for split {args.split} in {res / 'metrics'}")
    long = pd.concat([pd.read_csv(f, dtype={"horizon": str}) for f in files], ignore_index=True)
    atomic_write_csv(res / "metrics_long.csv", long)

    head = long[long.variable.isin(["all_macro", "all_micro"]) & (long.horizon == "all")
                & long.metric.isin(HEADLINE + ["nll_gauss"])]
    s = mean_std(head, ["model", "variable", "metric"])
    wide = s.pivot_table(index=["model", "variable", "n_seeds"], columns="metric",
                         values=["mean", "std"]).reset_index()
    present = [m for m in HEADLINE + ["nll_gauss"] if ("mean", m) in wide.columns]
    wide.columns = [f"{b}_{a}" if b else a for a, b in wide.columns]
    wide = _sort(wide.rename(columns={"variable": "average"}))
    cols = ["model", "average", "n_seeds"] + [f"{m}_{k}" for m in present for k in ("mean", "std")]
    atomic_write_csv(res / "summary.csv", wide[cols].round(5))
    cols = ["model", "average", "n_seeds"] + [f"{m}_mean" for m in present]

    hz = long[(long.variable == "all_micro") & (long.horizon != "all") & long.metric.isin(HEADLINE)]
    hz = mean_std(hz, ["model", "horizon", "metric"])
    hz["horizon"] = hz["horizon"].astype(int)
    atomic_write_csv(res / "by_horizon.csv", _sort(hz.sort_values(["horizon"])))

    var = long[~long.variable.str.startswith("all_") & (long.horizon == "all")]
    atomic_write_csv(res / "by_variable.csv", _sort(mean_std(var, ["model", "variable", "metric"])))

    mfiles = sorted((res / "mortality").glob("seed*.csv"))
    if mfiles:
        mort = pd.concat([pd.read_csv(f) for f in mfiles], ignore_index=True)
        agg = mort.groupby("model").agg(
            n_seeds=("seed", "count"), auroc=("auroc", "mean"), auroc_sd=("auroc", "std"),
            auprc=("auprc", "mean"), auprc_sd=("auprc", "std"),
            auroc_ci_seed0=("auroc_lo", "first"), auroc_ci_hi_seed0=("auroc_hi", "first"),
            prevalence=("prevalence", "first")).reset_index()
        atomic_write_csv(res / "mortality.csv", agg)
        print(agg.round(4).to_string(index=False))

    print(wide[wide.average == "all_macro"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
