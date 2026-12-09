"""Downstream mortality sanity check on the test set (set B).

  * RSSM probes:  logistic regression (encoder frozen; C chosen on val) on the filtered
                  state after 24h: probe_hz = [h_24, E_q z_24]; probe_state additionally
                  includes the observation memory l_24 (full Markov state, persist_state only).
  * GRU baseline: end-to-end GRU classifier on the first 24h (scripts/train.py with
                  configs/mortality_gru.yaml).

Usage:  python scripts/mortality.py --rssm configs/rssm.yaml configs/rssm_latent.yaml --gru configs/mortality_gru.yaml --seed 0
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml

from icuwm.data.dataset import load_split
from icuwm.utils.io import atomic_write_csv
from icuwm.eval.mortality import batched, bootstrap_ci, fit_linear_probe
from icuwm.models.registry import load_trained
from icuwm.train.utils import load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rssm", nargs="+", default=["configs/rssm.yaml"])
    ap.add_argument("--gru", default="configs/mortality_gru.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    set_seed(args.seed)

    gcfg = load_config(args.gru)
    dcfg = yaml.safe_load(open(gcfg["data"]))
    proc, c = dcfg["out_dir"], dcfg["context_hours"]
    splits = {s: load_split(proc, s) for s in ("train", "val", "test")}
    rows = []

    for path in args.rssm:
        rcfg = load_config(path)
        rssm, device = load_trained(rcfg, args.seed, c)
        probes = [("encode", "probe_hz")]           # [h, E_q z]
        if getattr(rssm, "persist", False):
            probes.append(("encode_state", "probe_state"))  # [h, E_q z, l]
        for fn, tag in probes:
            feats = {}
            for s, d in splits.items():
                torch.manual_seed(args.seed)
                feats[s] = batched(rssm, d, fn, device, hours=c)
            probe, val_auc = fit_linear_probe(feats["train"], splits["train"]["y_death"],
                                              feats["val"], splits["val"]["y_death"], seed=args.seed)
            p = probe.predict_proba(feats["test"])[:, 1]
            rows.append({"model": f"{rcfg['name']}_{tag}", "seed": args.seed, "val_auroc": val_auc,
                         **bootstrap_ci(splits["test"]["y_death"], p, args.n_boot, args.seed)})

    gru, device = load_trained(gcfg, args.seed, c)
    from sklearn.metrics import roc_auc_score
    val_auc = roc_auc_score(splits["val"]["y_death"], batched(gru, splits["val"], "predict_proba", device))
    p = batched(gru, splits["test"], "predict_proba", device)
    rows.append({"model": gcfg["name"], "seed": args.seed, "val_auroc": val_auc,
                 **bootstrap_ci(splits["test"]["y_death"], p, args.n_boot, args.seed)})

    df = pd.DataFrame(rows)
    out = Path(args.out) / "mortality"
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(out / f"seed{args.seed}.csv", df)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
