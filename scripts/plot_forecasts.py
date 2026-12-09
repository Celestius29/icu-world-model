"""Forecast plots with 50/90% bands for sample test patients.

Reads results/store/<model>_seed<seed>_test.npz written by scripts/evaluate.py.
Patients are drawn reproducibly from test patients with dense held-out observations.

Usage:  python scripts/plot_forecasts.py --models rssm rssm_latent transformer gru locf --seed 0
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from icuwm.data.dataset import load_normalizer, load_split
from icuwm.data.variables import TARGET_VARS, VAR_INDEX
from icuwm.eval.forecast import to_raw_units
from icuwm.eval.plots import plot_patients

DEFAULT_VARS = ["HR", "MAP", "Temp", "RespRate", "Urine", "Creatinine"]


def pick_patients(d, vars_, c, n, seed):
    idx = [VAR_INDEX[v] for v in vars_]
    fut = d["mask"][:, c:, idx].sum(1)                 # [N, V]
    ctx = d["mask"][:, :c, idx].sum(1)
    ok = np.where(((fut > 0) & (ctx > 0)).all(1))[0]   # every variable seen before and after
    dense = ok[np.argsort(-fut[ok].sum(1))][: max(4 * n, n)]
    return np.sort(np.random.default_rng(seed).choice(dense, n, replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rssm", "rssm_latent", "transformer", "gru", "locf"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--vars", nargs="+", default=DEFAULT_VARS)
    ap.add_argument("--n-patients", type=int, default=4)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    dcfg = yaml.safe_load(open(args.data))
    c = dcfg["context_hours"]
    norm = load_normalizer(dcfg["out_dir"])
    d = load_split(dcfg["out_dir"], "test")
    pats = pick_patients(d, args.vars, c, args.n_patients, seed=0)  # same patients for all models
    vidx = [VAR_INDEX[v] for v in args.vars]
    tidx = [TARGET_VARS.index(v) for v in args.vars]
    out = Path(args.results) / "plots"
    out.mkdir(parents=True, exist_ok=True)

    for model in args.models:
        f = Path(args.results) / "store" / f"{model}_seed{args.seed}_test.npz"
        if not f.exists():
            print(f"skip {model}: {f} not found (run scripts/evaluate.py first)")
            continue
        pr = np.load(f)
        assert (pr["record_id"] == d["record_id"]).all()
        q_raw = to_raw_units(pr["q"][:, pats].astype(np.float64), norm)[..., tidx]   # [Q, P, H, V]
        path = out / f"{model}_seed{args.seed}.png"
        plot_patients(d["record_id"][pats], args.vars, d["values_raw"][pats][..., vidx],
                      d["mask"][pats][..., vidx], q_raw, pr["qs"], c,
                      f"{model}: observe 0-24h, forecast 25-48h (test set)", path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
