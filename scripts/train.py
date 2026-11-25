"""Train a neural forecaster.

Usage:  python scripts/train.py --config configs/gru.yaml --seed 0
Writes runs/<name>/seed<seed>/{best.pt, train_log.csv, config.yaml}.
"""
import argparse
import json

import yaml

from icuwm.data.dataset import ICUDataset, load_split
from icuwm.models.registry import build_model
from icuwm.train.loop import train
from icuwm.train.utils import get_device, load_config, run_dir, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="override (for smoke tests)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    dcfg = yaml.safe_load(open(cfg["data"]))
    set_seed(args.seed, cfg["train"].get("deterministic", True))
    device = get_device(cfg.get("device", "auto"))

    proc = dcfg["out_dir"]
    tr, va = ICUDataset(load_split(proc, "train")), ICUDataset(load_split(proc, "val"))
    model = build_model(cfg, dcfg["context_hours"])
    n_params = sum(p.numel() for p in model.parameters())
    out = run_dir(cfg, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out / "config.yaml", "w"))
    print(f"{cfg['name']} seed={args.seed} params={n_params:,} device={device} -> {out}")

    res = train(model, tr, va, cfg, out, device, args.seed)
    json.dump({**res, "params": n_params}, open(out / "summary.json", "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
