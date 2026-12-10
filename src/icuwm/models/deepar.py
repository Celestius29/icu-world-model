"""DeepAR-style autoregressive GRU (Salinas et al., 2020) for the 24h -> 24h task.

One GRU cell runs over hours 0..46. At step t it reads hour t and emits a Gaussian for
every target at hour t+1. Training is one-step-ahead (teacher forcing) with masked
Gaussian NLL over hours 1..47.

Missing inputs: as in GluonTS DeepAR's imputation, a missing target value is replaced
by a sample from the model's own prediction for that hour (detached), and its mask
flag stays 0. Forecasting (hours c..47) feeds the model's samples in the same way, with
every mask flag 0 and delta counting up from the last real observation. So a forecast
input looks exactly like a missing input seen in training. MechVent (not a target) is
used only in the context window.

Forecasts are S sampled rollouts. Each gives per-hour Gaussians conditioned on its
sampled path, so the predictive distribution is an equal-weight mixture of S Gaussians
per cell: the same object, and the same scoring, as the RSSM. Early stopping uses the
open-loop val mixture NLL with ``k_val`` rollouts, as for the RSSM.

``locf_skip`` (default true, like the GRU/Transformer/GRU-D baselines): the head also
sees per-variable [last real value, has-value, age/48], and its mean is an offset from
the last real value.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ..data.variables import NON_TARGET, VAR_INDEX
from ..train.losses import gaussian_nll_elem, masked_gaussian_nll
from .heads import GaussianHead, mlp
from .inputs import DELTA_SCALE, INPUT_DIM, N_TARGETS, N_VARS, make_inputs, target_slice
from ..data.variables import TARGET_INDEX


class DeepARForecaster(nn.Module):
    def __init__(self, static_dim: int, context_hours: int = 24, horizon: int = 24,
                 hidden: int = 128, head_hidden: int = 128, dropout: float = 0.1,
                 locf_skip: bool = True, k_val: int = 16, n_samples: int = 100):
        super().__init__()
        self.c, self.h, self.locf_skip = context_hours, horizon, locf_skip
        self.k_val, self.n_samples = k_val, n_samples
        self.init = mlp(static_dim, hidden, hidden, layers=2)
        self.inp = nn.Linear(INPUT_DIM, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        extra = 3 * N_TARGETS if locf_skip else 0
        self.head = GaussianHead(hidden + static_dim + extra, (N_TARGETS,), hidden=head_hidden)
        self.register_buffer("tidx", torch.as_tensor(TARGET_INDEX))
        ctx_only = torch.zeros(N_VARS)
        for v in NON_TARGET:
            ctx_only[VAR_INDEX[v]] = 1.0
        self.register_buffer("ctx_only", ctx_only)

    # ---- core recurrence ---------------------------------------------------------------
    def _run(self, batch, k: int, open_loop: bool, t_end: int):
        """Run steps 0..t_end-1 for k replicas of the batch.

        Returns mu, logvar [k, B, t_end, 36]: predictions for hours 1..t_end.
        open_loop: hours >= c get no real observations (forecast mode)."""
        x, m, dl, s = batch["x"], batch["m"], batch["delta"], batch["static"]
        bsz, c = x.shape[0], self.c
        rep = lambda a: a.unsqueeze(0).expand(k, *a.shape).reshape(k * bsz, *a.shape[1:])
        x, m, dl, s = rep(x), rep(m), rep(dl), rep(s)
        h = torch.tanh(self.init(s))
        n = x.shape[0]
        last = x.new_zeros(n, N_TARGETS)
        has = x.new_zeros(n, N_TARGETS)
        pred_val = x.new_zeros(n, N_VARS)  # sampled prediction for the current hour
        mus, lvs = [], []
        for t in range(t_end):
            mt, dt = m[:, t], dl[:, t]
            if t >= c:
                mt = mt * (1 - self.ctx_only)             # MechVent: context only
                if open_loop:
                    mt = torch.zeros_like(mt)
                    dt = dl[:, c - 1] + (t - c + 1)       # no real observation since the context
            v = mt * x[:, t] + (1 - mt) * pred_val       # impute missing with own samples
            h = self.cell(self.inp(make_inputs(v, mt, dt)), h)
            mtt = mt.index_select(1, self.tidx)
            last = mtt * x[:, t].index_select(1, self.tidx) + (1 - mtt) * last
            has = torch.maximum(has, mtt)
            feats = [self.drop(h), s]
            if self.locf_skip:
                feats.append(torch.cat([last, has, dt.index_select(1, self.tidx) / DELTA_SCALE], -1))
            mu, lv = self.head(torch.cat(feats, -1))
            if self.locf_skip:
                mu = mu + last
            mus.append(mu)
            lvs.append(lv)
            samp = (mu + torch.exp(0.5 * lv) * torch.randn_like(mu)).detach()
            pred_val = x.new_zeros(n, N_VARS).index_copy(1, self.tidx, samp)
        mu = torch.stack(mus, 1).view(k, bsz, t_end, N_TARGETS)
        lv = torch.stack(lvs, 1).view(k, bsz, t_end, N_TARGETS)
        return mu, lv

    # ---- training ----------------------------------------------------------------------
    def loss(self, batch):
        t_end = batch["x"].shape[1] - 1
        mu, lv = self._run(batch, 1, open_loop=False, t_end=t_end)
        y, m = target_slice(batch["x"][:, 1:]), target_slice(batch["m"][:, 1:])
        nll = masked_gaussian_nll(y, mu[0], lv[0], m)
        return nll, {"nll": nll.detach()}

    def _forecast_comps(self, batch, k: int):
        c, h = self.c, self.h
        mu, lv = self._run(batch, k, open_loop=True, t_end=c + h - 1)
        return mu[:, :, c - 1:], lv[:, :, c - 1:]            # predictions for hours c..c+h-1

    def val_score(self, batch):
        c, h = self.c, self.h
        mu, lv = self._forecast_comps(batch, self.k_val)
        y, m = target_slice(batch["x"][:, c:c + h]), target_slice(batch["m"][:, c:c + h])
        ll = -gaussian_nll_elem(y.unsqueeze(0), mu, lv)
        nll = -(torch.logsumexp(ll, 0) - math.log(self.k_val))
        return (nll * m).sum(), m.sum()

    @torch.no_grad()
    def forecast(self, batch, n_samples: int | None = None):
        """Returns comp_mean, comp_var of shape [S, B, H, 36]."""
        mu, lv = self._forecast_comps(batch, n_samples or self.n_samples)
        return mu, lv.exp()
