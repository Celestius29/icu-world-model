"""Preprocess PhysioNet 2012 into cached .npz tensors.

Usage:  python scripts/preprocess.py --config configs/data.yaml
"""
import argparse
import time

import yaml

from icuwm.data.pipeline import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    t0 = time.time()
    arrays = run(cfg)
    for name, a in arrays.items():
        print(f"{name:5s} N={len(a['record_id']):5d}  values={a['values'].shape}  "
              f"mortality={a['y_death'].mean():.3f}  obs_rate={a['mask'].mean():.3f}")
    print(f"done in {time.time() - t0:.0f}s -> {cfg['out_dir']}")
