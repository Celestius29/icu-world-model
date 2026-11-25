"""Generic training loop with early stopping.

A model must implement ``loss(batch) -> (scalar_loss, logs: dict[str, float])``.
Optionally ``val_score(batch) -> (score_sum, count)`` defines the early-stopping
criterion (lower is better); by default the mean val loss is used.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .utils import save_checkpoint


def _to(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate_val(model, loader, device) -> float:
    model.eval()
    total, count = 0.0, 0.0
    for batch in loader:
        batch = _to(batch, device)
        if hasattr(model, "val_score"):
            s, n = model.val_score(batch)
        else:
            loss, _ = model.loss(batch)
            s, n = loss * len(batch["x"]), len(batch["x"])
        total += float(s)
        count += float(n)
    return total / max(count, 1.0)


def train(model, train_ds, val_ds, cfg: dict, out_dir: Path, device, seed: int) -> dict:
    tc = cfg["train"]
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, generator=g, drop_last=True)
    vl = DataLoader(val_ds, batch_size=tc.get("eval_batch_size", 512), shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    model.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.csv"
    best, best_epoch, bad = float("inf"), -1, 0
    with open(log_path, "w", newline="") as fh:
        writer = None
        for epoch in range(1, tc["epochs"] + 1):
            model.train()
            if hasattr(model, "set_epoch"):
                model.set_epoch(epoch)
            t0, sums, nb = time.time(), {}, 0
            for batch in tl:
                batch = _to(batch, device)
                loss, logs = model.loss(batch)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 1.0))
                opt.step()
                for k, v in logs.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                nb += 1
            val = evaluate_val(model, vl, device)
            row = {"epoch": epoch, **{f"train_{k}": v / nb for k, v in sums.items()},
                   "val_score": val, "sec": time.time() - t0}
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            improved = val < best - 1e-4
            if improved:
                best, best_epoch, bad = val, epoch, 0
                save_checkpoint(out_dir / "best.pt", model, cfg, {"epoch": epoch, "val_score": val})
            else:
                bad += 1
            print(f"epoch {epoch:3d}  " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()
                                                    if k not in ("epoch",)) + ("  *" if improved else ""))
            if bad >= tc.get("patience", 10):
                print(f"early stop at epoch {epoch}; best epoch {best_epoch} val={best:.4f}")
                break
    return {"best_val": best, "best_epoch": best_epoch}
