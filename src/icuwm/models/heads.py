"""Shared building blocks."""
from __future__ import annotations

import torch
from torch import nn

MIN_LOGVAR, MAX_LOGVAR = -6.0, 4.0


def mlp(i: int, h: int, o: int, layers: int = 2, dropout: float = 0.0) -> nn.Sequential:
    mods, d = [], i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.ELU(), nn.Dropout(dropout)]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


def bound_logvar(raw: torch.Tensor) -> torch.Tensor:
    """Smoothly bound log-variance to [MIN_LOGVAR, MAX_LOGVAR]."""
    return MIN_LOGVAR + (MAX_LOGVAR - MIN_LOGVAR) * torch.sigmoid(raw)


class GaussianHead(nn.Module):
    """Linear/MLP map to (mean, logvar), each of shape [..., *out_shape]."""

    def __init__(self, in_dim: int, out_shape: tuple[int, ...], hidden: int = 0):
        super().__init__()
        self.out_shape = out_shape
        n = 1
        for s in out_shape:
            n *= s
        self.net = mlp(in_dim, hidden, 2 * n, layers=2) if hidden else nn.Linear(in_dim, 2 * n)

    def forward(self, h):
        out = self.net(h).view(*h.shape[:-1], 2, *self.out_shape)
        mean, raw = out.unbind(dim=h.dim() - 1)
        return mean, bound_logvar(raw)
