"""Train a neural forecaster (resumable).

Usage:  python scripts/train.py --config configs/gru.yaml --seed 0 [--runs-root runs]
Writes <runs-root>/<name>/seed<seed>/{best.pt, last.pt, train_log.csv, config.yaml, summary.json}.

summary.json is the done marker: if it exists the run is skipped. Otherwise, if last.pt
exists, training resumes from it (same next epoch as an uninterrupted run).
"""
import argparse
import json

import yaml

from icuwm.data.dataset import ICUDataset, load_split
from icuwm.models.registry import build_model
from icuwm.train.loop import train
from icuwm.train.utils import get_device, load_config, run_dir, set_seed
from icuwm.utils.io import atomic_write_json, atomic_write_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="override (for smoke tests)")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--no-resume", action="store_true", help="ignore an existing last.pt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    out = run_dir(cfg, args.seed, args.runs_root)
    if (out / "summary.json").exists():
        print(f"{cfg['name']} seed={args.seed}: {out / 'summary.json'} exists, skipping")
        return
    dcfg = yaml.safe_load(open(cfg["data"]))
    set_seed(args.seed, cfg["train"].get("deterministic", True))
    device = get_device(cfg.get("device", "auto"))

    proc = dcfg["out_dir"]
    tr, va = ICUDataset(load_split(proc, "train")), ICUDataset(load_split(proc, "val"))
    model = build_model(cfg, dcfg["context_hours"])
    n_params = sum(p.numel() for p in model.parameters())
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "config.yaml", yaml.safe_dump(cfg))
    print(f"{cfg['name']} seed={args.seed} params={n_params:,} device={device} -> {out}", flush=True)

    res = train(model, tr, va, cfg, out, device, args.seed, resume=not args.no_resume)
    atomic_write_json(out / "summary.json", {**res, "params": n_params})
    print(res)


if __name__ == "__main__":
    main()
