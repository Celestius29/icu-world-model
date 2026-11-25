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


def target_slice(t: torch.Tensor) -> torch.Tensor:
    """Select the 36 target variables from the last dim."""
    idx = torch.as_tensor(TARGET_INDEX, device=t.device)
    return t.index_select(-1, idx)
