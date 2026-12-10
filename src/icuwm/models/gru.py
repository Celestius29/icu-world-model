"""GRU forecaster: encode the 24h context, emit a direct multi-horizon Gaussian forecast."""
from __future__ import annotations

import torch
from torch import nn

from ..train.losses import masked_gaussian_nll
from .heads import GaussianHead, mlp
from .inputs import INPUT_DIM, N_PERSIST, N_TARGETS, last_observed, make_inputs, target_slice


class GRUEncoder(nn.Module):
    """Mask-aware GRU over hourly inputs; static features set the initial hidden state."""

    def __init__(self, static_dim: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.layers, self.hidden = layers, hidden
        self.init = mlp(static_dim, hidden, hidden * layers, layers=2)
        self.inp = nn.Linear(INPUT_DIM, hidden)
        # Stacked single-layer GRUs with explicit inter-layer dropout: same semantics as
        # nn.GRU(num_layers, dropout), but avoids cuDNN's RNN dropout state, which makes
        # the process exit with code 127 at shutdown on Windows (torch 2.11 + cu128).
        self.grus = nn.ModuleList([nn.GRU(hidden, hidden, batch_first=True) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, m, delta, static):
        h0 = torch.tanh(self.init(static)).view(-1, self.layers, self.hidden)
        out = self.inp(make_inputs(x, m, delta))
        for i, gru in enumerate(self.grus):
            if i > 0:
                out = self.drop(out)
            out, hn = gru(out, h0[:, i].unsqueeze(0).contiguous())
        return out, hn[-1]


class DirectGaussianForecaster(nn.Module):
    """Shared training/inference for models whose forward(batch) returns a direct
    multi-horizon Gaussian (mean, logvar) of shape [B, H, 36] for hours c..c+H-1."""

    def _targets(self, batch):
        c = self.c
        return target_slice(batch["x"][:, c:c + self.h]), target_slice(batch["m"][:, c:c + self.h])

    def loss(self, batch):
        mu, logvar = self(batch)
        y, m = self._targets(batch)
        nll = masked_gaussian_nll(y, mu, logvar, m)
        return nll, {"nll": nll.detach()}

    def val_score(self, batch):
        mu, logvar = self(batch)
        y, m = self._targets(batch)
        return masked_gaussian_nll(y, mu, logvar, m) * m.sum(), m.sum()

    @torch.no_grad()
    def forecast(self, batch):
        mu, logvar = self(batch)
        return mu, logvar.exp()


class GRUForecaster(DirectGaussianForecaster):
    """If ``locf_skip``: the head also sees per-variable [last value, has-value, age] from
    the context and predicts the mean as an offset from the last observed value.
    ``cell="grud"`` swaps the encoder for GRU-D (models/grud.py); everything else is shared."""

    def __init__(self, static_dim: int, context_hours: int = 24, horizon: int = 24,
                 hidden: int = 128, layers: int = 2, dropout: float = 0.1, head_hidden: int = 256,
                 locf_skip: bool = True, cell: str = "gru"):
        super().__init__()
        self.c, self.h, self.locf_skip = context_hours, horizon, locf_skip
        if cell == "gru":
            self.enc = GRUEncoder(static_dim, hidden, layers, dropout)
        elif cell == "grud":
            from .grud import GRUDEncoder
            self.enc = GRUDEncoder(static_dim, hidden, dropout)
        else:
            raise ValueError(f"unknown cell {cell!r}")
        extra = N_PERSIST if locf_skip else 0
        self.head = GaussianHead(hidden + static_dim + extra, (horizon, N_TARGETS), hidden=head_hidden)

    def forward(self, batch):
        c = self.c
        x, m, dl = batch["x"][:, :c], batch["m"][:, :c], batch["delta"][:, :c]
        _, h = self.enc(x, m, dl, batch["static"])
        if not self.locf_skip:
            return self.head(torch.cat([h, batch["static"]], -1))
        last, feats = last_observed(x, m, dl)
        mu, logvar = self.head(torch.cat([h, batch["static"], feats], -1))
        return mu + last.unsqueeze(1), logvar
