"""Evaluate a forecaster on a split: predict -> prediction store -> scores.

Usage:
  python scripts/evaluate.py --config configs/baselines/locf.yaml --split test
  python scripts/evaluate.py --config configs/rssm.yaml --seed 0 --split val

Writes (atomically)
  <out>/store/<model>_seed<k>_<split>.npz    predictions (see icuwm/eval/predstore.py)
  <out>/metrics/<model>_seed<k>_<split>.json metrics rows + metadata (the done marker)
  <out>/metrics/<model>_seed<k>_<split>.csv  same rows, for make_table.py

Skips the run if the metrics JSON exists (use --force to redo). If only the store exists
(e.g. a crash during scoring), scoring restarts from the store without the GPU.
"""
import argparse
import json
import time
from pathlib import Path

import yaml

from icuwm.data.dataset import load_normalizer, load_split
from icuwm.eval.predstore import load_store, store_from_forecast, store_path
from icuwm.eval.score import score_store
from icuwm.utils.io import atomic_write_csv, atomic_write_json, atomic_write_text

N_PER_COMP = 4


def metrics_path(out, tag):
    return Path(out) / "metrics" / f"{tag}.json"


def write_metrics(df, out, tag, meta):
    atomic_write_csv(Path(out) / "metrics" / f"{tag}.csv", df)
    atomic_write_json(metrics_path(out, tag), {"meta": meta, "rows": df.to_dict(orient="records")})


def score_and_write(spath, out, tag, norm, seed, model, split, t0):
    st = load_store(spath)
    npc = st.meta.get("score_n_per_comp", N_PER_COMP)
    df = score_store(st, norm, n_per_comp=npc, seed=seed)
    df["horizon"] = df["horizon"].astype(str)
    df.insert(0, "split", split)
    df.insert(0, "seed", seed)
    df.insert(0, "model", model)
    meta = {**st.meta, "score_seed": seed, "n_per_comp": npc, "store": spath.as_posix()}
    write_metrics(df, out, tag, meta)
    pick = df[(df.variable == "all_macro") & (df.horizon == "all")].set_index("metric")["value"]
    print(f"[{tag}] macro over 36 vars ({time.time() - t0:.0f}s): " +
          "  ".join(f"{k}={pick[k]:.4f}" for k in ["mae", "rmse", "nll", "crps", "cover50", "cover90"]),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--chunk", type=int, default=256, help="patients per inference chunk")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dcfg = yaml.safe_load(open(cfg["data"]))
    proc, c = dcfg["out_dir"], dcfg["context_hours"]
    name = cfg["name"]
    tag = f"{name}_seed{args.seed}_{args.split}"
    if metrics_path(args.out, tag).exists() and not args.force:
        print(f"[{tag}] done, skipping (--force to redo)")
        return
    t0 = time.time()
    norm = load_normalizer(proc)
    spath = store_path(args.out, name, args.seed, args.split)
    # keep the normaliser next to the stores so verify.py needs nothing from data/
    atomic_write_text(spath.parent / "norm_stats.json",
                      (Path(proc) / "norm_stats.json").read_text(encoding="utf-8"))

    if args.force or not spath.exists():
        data = load_split(proc, args.split)
        meta = {"model": name, "seed": args.seed, "split": args.split, "config": args.config,
                "runs_root": args.runs_root, "context_hours": c}
        if cfg["model"] == "ensemble":   # mixture of member seeds' stores; no GPU
            from icuwm.models.ensemble import build_ensemble_store
            ens = cfg["ensemble"]
            member = yaml.safe_load(open(ens["config"]))["name"]
            build_ensemble_store(member, ens["seeds"], args.split, args.out, spath,
                                 {**meta, "member_config": ens["config"]},
                                 n_per_comp=ens.get("n_per_comp", 80), seed=args.seed)
            print(f"[{tag}] store written ({time.time() - t0:.0f}s): {spath}", flush=True)
            return score_and_write(spath, args.out, tag, norm, args.seed, name, args.split, t0)
        fc = get_forecaster_lazy(cfg, args, proc, c)
        if hasattr(fc, "predict_to_store"):
            fc.predict_to_store(data, c, spath, meta, seed=args.seed)
        else:
            store_from_forecast(fc.predict(data), data, c, spath, meta, seed=args.seed)
        print(f"[{tag}] store written ({time.time() - t0:.0f}s): {spath}", flush=True)
    else:
        print(f"[{tag}] store exists, scoring only", flush=True)
    score_and_write(spath, args.out, tag, norm, args.seed, name, args.split, t0)


def get_forecaster_lazy(cfg, args, proc, c):
    from icuwm.models.registry import get_forecaster
    return get_forecaster(cfg, args.seed, proc, c, runs_root=args.runs_root, batch_size=args.chunk)


if __name__ == "__main__":
    main()
