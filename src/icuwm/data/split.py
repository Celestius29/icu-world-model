"""Patient-level splits: set A -> train/val (stratified by mortality), set B -> test."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def stratified_split(record_ids: np.ndarray, y: np.ndarray, val_frac: float, seed: int):
    """Return (train_ids, val_ids), sorted, stratified on y."""
    tr, va = train_test_split(record_ids, test_size=val_frac, stratify=y, random_state=seed)
    return np.sort(tr), np.sort(va)


def assert_disjoint(splits: dict[str, np.ndarray]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = np.intersect1d(splits[a], splits[b])
            if len(inter):
                raise AssertionError(f"leakage: {len(inter)} RecordIDs in both {a} and {b}")
