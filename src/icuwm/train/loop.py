"""Generic training loop with early stopping, resumable after a crash.

A model must implement ``loss(batch) -> (scalar_loss, logs: dict[str, float])``.
Optionally ``val_score(batch) -> (score_sum, count)`` defines the early-stopping
criterion (lower is better); by default the mean val loss is used.

Crash safety: after every epoch ``last.pt`` is written atomically with the model,
optimiser, early-stopping counters, python/numpy/torch(CPU+CUDA) RNG states and the
DataLoader generator state. ``train`` resumes from it, so an interrupted run continues
with the same next epoch as an uninterrupted one. ``best.pt`` is also written atomically.
"""
from __future__ import annotations

import csv
import io
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..utils.io import atomic_torch_save, atomic_write_text
from .utils import load_checkpoint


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


def _rng_state(g: torch.Generator) -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(),
          "torch": torch.get_rng_state(), "loader": g.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict, g: torch.Generator) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())
    g.set_state(st["loader"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])


def _read_log(path: Path, upto_epoch: int) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return [r for r in csv.DictReader(fh) if int(r["epoch"]) <= upto_epoch]


def train(model, train_ds, val_ds, cfg: dict, out_dir: Path, device, seed: int,
          resume: bool = True, stop_after: int | None = None) -> dict:
    """Train with early stopping on val. ``stop_after`` (tests only) simulates a crash
    after that many epochs of this call, leaving ``last.pt`` behind."""
    tc = cfg["train"]
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, generator=g, drop_last=True)
    vl = DataLoader(val_ds, batch_size=tc.get("eval_batch_size", 512), shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    model.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, last_path = out_dir / "train_log.csv", out_dir / "last.pt"
    best, best_epoch, bad, start, stopped = float("inf"), -1, 0, 1, False
    rows: list[dict] = []
    if resume and last_path.exists():
        ck = load_checkpoint(last_path, map_location=device)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        best, best_epoch, bad, stopped = ck["best"], ck["best_epoch"], ck["bad"], ck["stopped"]
        start = ck["epoch"] + 1
        _set_rng_state(ck["rng"], g)
        rows = _read_log(log_path, ck["epoch"])
        print(f"resumed from {last_path} at epoch {start} (best epoch {best_epoch}, val={best:.4f})")

    patience, n_epochs, done_now = tc.get("patience", 10), tc["epochs"], 0
    writer = None
    if rows:  # drop log rows written after the last checkpoint, atomically, then append
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        atomic_write_text(log_path, buf.getvalue())
    with open(log_path, "a" if rows else "w", newline="") as fh:
        if rows:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        for epoch in range(start, n_epochs + 1):
            if stopped:
                break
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
                writer = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            improved = val < best - 1e-4
            if improved:
                best, best_epoch, bad = val, epoch, 0
                atomic_torch_save(out_dir / "best.pt", {"state_dict": model.state_dict(), "config": cfg,
                                                        "epoch": epoch, "val_score": val})
            else:
                bad += 1
            stopped = bad >= patience
            atomic_torch_save(last_path, {"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                                          "epoch": epoch, "best": best, "best_epoch": best_epoch,
                                          "bad": bad, "stopped": stopped, "rng": _rng_state(g),
                                          "config": cfg})
            print(f"epoch {epoch:3d}  " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()
                                                    if k not in ("epoch",)) + ("  *" if improved else ""),
                  flush=True)
            if stopped:
                print(f"early stop at epoch {epoch}; best epoch {best_epoch} val={best:.4f}")
            done_now += 1
            if stop_after is not None and done_now >= stop_after and not stopped:
                return {"interrupted": True, "epoch": epoch}
    return {"best_val": best, "best_epoch": best_epoch}
