"""GRU-D encoder (Che et al., 2018, "Recurrent neural networks for multivariate time
series with missing values").

At each hour t, with mask m_t, hours since last observation delta_t, and the last
observed value x_last (forward-filled, before hour t):
  input decay   gamma_x = exp(-relu(w_x * delta_t + b_x))          (per variable)
  imputed input x_hat   = m x + (1 - m) (gamma_x x_last + (1 - gamma_x) x_mean)
  hidden decay  gamma_h = exp(-relu(W_h delta_t + b_h))
  update        h_t     = GRUCell([x_hat, m], gamma_h * h_{t-1})

x_mean is the empirical train mean. The normaliser z-scores every variable on train
observed entries, so in normalised space x_mean = 0 exactly, except MechVent, which is
left untransformed and is always 1 when observed. As in our GRU baseline, the static
features set h_0. The forecasting head
(and persistence skip) is GRUForecaster's, so the comparison isolates the decay cell.
"""
from __future__ import annotations

import torch
from torch import nn

from ..data.variables import VAR_INDEX
from .heads import mlp
from .inputs import N_VARS


class GRUDEncoder(nn.Module):
    def __init__(self, static_dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.hidden = hidden
        self.init = mlp(static_dim, hidden, hidden, layers=2)
        self.w_x = nn.Parameter(torch.full((N_VARS,), 0.05))  # > 0 so relu passes gradients
        self.b_x = nn.Parameter(torch.zeros(N_VARS))
        self.decay_h = nn.Linear(N_VARS, hidden)
        self.cell = nn.GRUCell(2 * N_VARS, hidden)
        x_mean = torch.zeros(N_VARS)
        x_mean[VAR_INDEX["MechVent"]] = 1.0   # untransformed indicator (see docstring)
        self.register_buffer("x_mean", x_mean)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, m, delta, static):
        """x, m, delta: [B, T, 37] (normalised, 0 where missing; delta in hours)."""
        b, t, _ = x.shape
        h = torch.tanh(self.init(static))
        x_last = self.x_mean.expand(b, -1)
        outs = []
        for i in range(t):
            xi, mi, di = x[:, i], m[:, i], delta[:, i]
            g_x = torch.exp(-torch.relu(self.w_x * di + self.b_x))
            x_hat = mi * xi + (1 - mi) * (g_x * x_last + (1 - g_x) * self.x_mean)
            g_h = torch.exp(-torch.relu(self.decay_h(di)))
            h = self.cell(torch.cat([x_hat, mi], -1), g_h * h)
            x_last = mi * xi + (1 - mi) * x_last
            outs.append(h)
        out = torch.stack(outs, 1)
        return out, self.drop(h)
