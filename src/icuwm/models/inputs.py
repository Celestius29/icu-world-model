"""Mask-aware input features shared by all neural models."""
from __future__ import annotations

import torch

from ..data.variables import TARGET_INDEX

N_VARS = 37
N_TARGETS = len(TARGET_INDEX)
INPUT_DIM = 3 * N_VARS  # [x * m, m, delta]
DELTA_SCALE = 48.0


def make_inputs(x, m, delta):
    """[B, T, 37] x3 -> [B, T, 111]: normalised values (0 if missing), mask, scaled delta."""
    return torch.cat([x * m, m, delta / DELTA_SCALE], dim=-1)


def last_observed(x, m, delta):
    """Persistence features from a context window [B, T, 37] for the 36 targets.

    Returns (last [B,36] normalised last value, 0 if never observed;
             feats [B,108] = [last, has, age/48]), with age = hours since that value
    measured at the end of the window.
    """
    xt, mt, dt = target_slice(x), target_slice(m), target_slice(delta)
    t = torch.arange(xt.shape[1], device=x.device).view(1, -1, 1)
    idx = torch.where(mt > 0, t, torch.full_like(t, -1)).amax(1)       # [B, 36]
    has = (idx >= 0).float()
    last = torch.gather(xt, 1, idx.clamp_min(0).unsqueeze(1)).squeeze(1) * has
    age = dt[:, -1]  # hours since last observation at the final context bin
    return last, torch.cat([last, has, age / DELTA_SCALE], -1)


N_PERSIST = 3 * 36


def target_slice(t: torch.Tensor) -> torch.Tensor:
    """Select the 36 target variables from the last dim."""
    idx = torch.as_tensor(TARGET_INDEX, device=t.device)
    return t.index_select(-1, idx)
