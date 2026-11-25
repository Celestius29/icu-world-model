"""Evaluate a forecaster on a split; writes long-form metrics CSV and prediction quantiles.

Usage:
  python scripts/evaluate.py --config configs/baselines/locf.yaml --split test
  python scripts/evaluate.py --config configs/gru.yaml --seed 0 --split test
"""
import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from icuwm.data.dataset import load_normalizer, load_split
from icuwm.eval.forecast import evaluate_forecast
from icuwm.eval.metrics import Forecast
from icuwm.models.registry import get_forecaster


def quantiles(fc: Forecast, qs=(0.05, 0.25, 0.5, 0.75, 0.95), n_per_comp=4, seed=0):
    from scipy.stats import norm
    if not fc.is_mixture:
        sd = np.sqrt(fc.var)
        return np.stack([fc.mean + norm.ppf(q) * sd for q in qs]).astype(np.float32)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(0, fc.mean.shape[0], 256):
        f = fc.subset(slice(i, i + 256))
        eps = rng.standard_normal((n_per_comp,) + f.comp_mean.shape)
        x = (f.comp_mean[None] + np.sqrt(f.comp_var)[None] * eps).reshape((-1,) + f.mean.shape)
        out.append(np.quantile(x, qs, axis=0))
    return np.concatenate(out, axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dcfg = yaml.safe_load(open(cfg["data"]))
    proc, c = dcfg["out_dir"], dcfg["context_hours"]
    norm = load_normalizer(proc)
    data = load_split(proc, args.split)

    t0 = time.time()
    forecaster = get_forecaster(cfg, args.seed, proc, c)
    fc = forecaster.predict(data)
    df, _ = evaluate_forecast(fc, data, norm, c, seed=args.seed)
    df.insert(0, "split", args.split)
    df.insert(0, "seed", args.seed)
    df.insert(0, "model", cfg["name"])

    out = Path(args.out)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    tag = f"{cfg['name']}_seed{args.seed}_{args.split}"
    df.to_csv(out / "metrics" / f"{tag}.csv", index=False)
    np.savez_compressed(out / "preds" / f"{tag}.npz", record_id=data["record_id"],
                        mean=fc.mean.astype(np.float32), var=fc.var.astype(np.float32),
                        q=quantiles(fc, seed=args.seed), qs=np.array([0.05, 0.25, 0.5, 0.75, 0.95]))

    pick = df[(df.variable == "all_macro") & (df.horizon == "all")].set_index("metric")["value"]
    print(f"[{tag}] macro over 36 vars ({time.time() - t0:.0f}s): " +
          "  ".join(f"{k}={pick[k]:.4f}" for k in ["mae", "rmse", "nll", "crps", "cover50", "cover90"]))


if __name__ == "__main__":
    main()
