"""Map a config to a fitted/loaded forecaster exposing ``predict(split_dict) -> Forecast``."""
from __future__ import annotations

from ..data.dataset import load_split
from .baselines import BASELINES


def get_forecaster(cfg: dict, seed: int, processed: str, context_hours: int):
    kind = cfg["model"]
    if kind in BASELINES:
        # deterministic, fitted on train only; seed is irrelevant
        return BASELINES[kind](context_hours).fit(load_split(processed, "train"))
    raise ValueError(f"unknown model type {kind!r}")
