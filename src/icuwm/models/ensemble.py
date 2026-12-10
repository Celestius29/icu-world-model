"""Deep ensemble (Lakshminarayanan et al., 2017) built from saved predictions.

The ensemble forecast is the equal-weight mixture of the members' Gaussians. Members are
independent training seeds of one config, read from their prediction stores, so no GPU
or checkpoint is needed. Membership is fixed in the config (all seeds), not selected.

With only S members, scoring draws ``n_per_comp`` samples per component (default 80,
i.e. 400 in total, like the RSSM's 100 x 4) for CRPS and coverage. The value is
recorded in the store's meta, and evaluate.py and verify.py read it from there.
"""
from __future__ import annotations

import numpy as np

from ..eval.predstore import StoreWriter, load_store, mixture_quantiles, store_path


def build_ensemble_store(member_cfg_name: str, seeds: list[int], split: str, results: str,
                         path, meta: dict, n_per_comp: int = 80, seed: int = 0,
                         chunk: int = 128) -> None:
    members = [load_store(store_path(results, member_cfg_name, s, split), components=False)
               for s in seeds]
    ref = members[0]
    for st in members[1:]:
        if not (np.array_equal(st.cell_idx, ref.cell_idx) and np.array_equal(st.record_id, ref.record_id)):
            raise ValueError("ensemble members disagree on patients or observed cells")
        if st.is_mixture:
            raise ValueError("ensemble members must be Gaussian forecasts")
    n, h, d = ref.shape
    mask = np.zeros(n * h * d, bool)
    mask[ref.cell_idx] = True
    y, y_raw = np.zeros(n * h * d), np.zeros(n * h * d)
    y[ref.cell_idx], y_raw[ref.cell_idx] = ref.y, ref.y_raw
    w = StoreWriter(mask.reshape(n, h, d), y.reshape(n, h, d), y_raw.reshape(n, h, d),
                    ref.record_id, mixture=True)
    rng = np.random.default_rng(seed)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        cm = np.stack([st.mean[sl] for st in members]).astype(np.float64)   # [S, B, H, D]
        cv = np.stack([st.var[sl] for st in members]).astype(np.float64)
        mean = cm.mean(0)
        var = np.maximum((cv + cm ** 2).mean(0) - mean ** 2, 1e-8)
        q = mixture_quantiles(cm.astype(np.float32), cv.astype(np.float32), rng, n_per_comp=n_per_comp)
        w.add(i, mean, var, q, cm, cv)
    w.save(path, {**meta, "members": [f"{member_cfg_name}_seed{s}_{split}" for s in seeds],
                  "score_n_per_comp": n_per_comp, "chunk": chunk})
