"""Downstream in-hospital mortality from the first 24h: metrics, bootstrap CIs, probes."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.dataset import ICUDataset


def bootstrap_ci(y, p, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Point estimates and percentile bootstrap CIs for AUROC and AUPRC."""
    rng = np.random.default_rng(seed)
    res = {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p)}
    boots = {"auroc": [], "auprc": []}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        boots["auroc"].append(roc_auc_score(y[idx], p[idx]))
        boots["auprc"].append(average_precision_score(y[idx], p[idx]))
    for k, v in boots.items():
        res[f"{k}_lo"], res[f"{k}_hi"] = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    res["prevalence"] = float(y.mean())
    return res


@torch.no_grad()
def batched(model, d: dict, fn: str, device, bs: int = 256, **kw) -> np.ndarray:
    ds = ICUDataset(d)
    tensors = {"x": ds.x, "m": ds.m, "delta": ds.delta, "static": ds.s, "y": ds.y}
    out = []
    for i in range(0, len(ds), bs):
        batch = {k: v[i:i + bs].to(device) for k, v in tensors.items()}
        out.append(getattr(model, fn)(batch, **kw).float().cpu().numpy())
    return np.concatenate(out)


def fit_linear_probe(f_tr, y_tr, f_va, y_va, cs=(0.001, 0.01, 0.1, 1.0, 10.0), seed: int = 0):
    """L2 logistic regression on standardised features; C selected on val AUROC.
    The returned model is fitted on train only (val is used for selection only)."""
    best, best_auc = None, -1.0
    for c in cs:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=c, max_iter=5000, random_state=seed))
        clf.fit(f_tr, y_tr)
        auc = roc_auc_score(y_va, clf.predict_proba(f_va)[:, 1])
        if auc > best_auc:
            best, best_auc = clf, auc
    return best, best_auc
