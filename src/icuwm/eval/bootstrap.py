"""Patient-level bootstrap for macro-averaged forecast metrics, from prediction stores.

For each model, per-cell scores are recomputed from the stores exactly as in
evaluate.py (same scoring seed and draws per component), averaged over the model's
seeds, and reduced to per-(patient, variable) sums S[p, d] and counts C[p, d]. Seeds
share the same observed cells, so this seed average gives the same macro metric as
averaging the per-seed macro metrics, i.e. the numbers in the main table.

A bootstrap replicate resamples patients with replacement (weights w = counts of each
patient); its macro metric is mean_d (w @ S[:, d]) / (w @ C[:, d]). All models use the
same replicates, so paired differences are computed on identical resamples.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .predstore import load_store, store_path
from .score import flat_scores

METRICS = ("abs_err", "nll", "crps")


def patient_sums(results: str | Path, model: str, seeds: list[int], split: str = "test"):
    """Returns (S: dict metric -> [N, D] seed-averaged score sums, C: [N, D] counts, record_id)."""
    S, C, rid = None, None, None
    for seed in seeds:
        st = load_store(store_path(results, model, seed, split))
        meta = json.load(open(Path(results) / "metrics" / f"{model}_seed{seed}_{split}.json"))["meta"]
        sc = flat_scores(st, n_per_comp=meta["n_per_comp"], seed=meta["score_seed"])
        p, _, d = st.cell_coords()
        n, _, nd = st.shape
        if S is None:
            S = {k: np.zeros((n, nd)) for k in METRICS}
            C = np.zeros((n, nd))
            np.add.at(C, (p, d), 1.0)
            rid = st.record_id
        elif not np.array_equal(rid, st.record_id):
            raise ValueError("stores disagree on patients")
        for k in METRICS:
            np.add.at(S[k], (p, d), sc[k] / len(seeds))
    return S, C, rid


def macro(S: np.ndarray, C: np.ndarray, w: np.ndarray | None = None, var_idx=None) -> np.ndarray:
    """Macro average over variables; w [B, N] patient weights (None = original sample)."""
    if var_idx is not None:
        S, C = S[:, var_idx], C[:, var_idx]
    if w is None:
        w = np.ones((1, S.shape[0]))
    num, den = w @ S, w @ C
    with np.errstate(invalid="ignore", divide="ignore"):
        per_var = np.where(den > 0, num / den, np.nan)
    return np.nanmean(per_var, axis=1)


def replicate_weights(n: int, n_boot: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, n))
    for b in range(n_boot):
        w[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return w
