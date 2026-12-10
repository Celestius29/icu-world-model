"""mTAN-style encoder-decoder (Shukla & Marlin, 2021, "Multi-time attention networks for
irregularly sampled time series"), deterministic variant with a Gaussian output head.

Encoder (mTAND-Enc): a learned continuous-time embedding phi(t) (one linear and
d_time-1 sinusoidal features). Each of R reference times attends to the observed context
times with per-variable masking: weights are softmax over observed times only, for each
variable separately, so a variable's interpolant uses only its own observations. Values
and the attention mass on observed times (an interpolated mask) feed a bidirectional
GRU over the R reference points, together with the static features.

Decoder: each forecast hour attends to the encoder states at the reference times (time
attention again) and a Gaussian head outputs the 36 targets. As in the other baselines,
``locf_skip`` makes the mean an offset from the last observed context value.

On hourly bins the observation times are bin centres. The model still differs from the
GRU: it interpolates in continuous time with learned, per-variable-masked attention
rather than reading the grid step by step.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .gru import DirectGaussianForecaster
from .heads import GaussianHead
from .inputs import N_PERSIST, N_TARGETS, N_VARS, last_observed

T_SCALE = 48.0


class TimeEmbedding(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, d - 1)

    def forward(self, t):                      # t [..., 1] in hours / 48
        return torch.cat([self.lin(t), torch.sin(self.per(t))], -1)


class MTANForecaster(DirectGaussianForecaster):
    def __init__(self, static_dim: int, context_hours: int = 24, horizon: int = 24,
                 d_time: int = 32, heads: int = 2, n_ref: int = 24, hidden: int = 128,
                 head_hidden: int = 128, dropout: float = 0.1, locf_skip: bool = True):
        super().__init__()
        self.c, self.h, self.locf_skip = context_hours, horizon, locf_skip
        self.heads, self.d_time = heads, d_time
        self.emb = TimeEmbedding(d_time)
        self.q_enc = nn.Linear(d_time, d_time * heads)
        self.k_enc = nn.Linear(d_time, d_time * heads)
        self.enc_in = nn.Linear(2 * heads * N_VARS + static_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.q_dec = nn.Linear(d_time, d_time)
        self.k_dec = nn.Linear(d_time, d_time)
        self.drop = nn.Dropout(dropout)
        extra = N_PERSIST if locf_skip else 0
        self.head = GaussianHead(2 * hidden + static_dim + extra, (N_TARGETS,), hidden=head_hidden)
        ref = torch.linspace(0, context_hours, n_ref)
        self.register_buffer("t_ref", (ref / T_SCALE).unsqueeze(-1))
        self.register_buffer("t_ctx", ((torch.arange(context_hours) + 0.5) / T_SCALE).unsqueeze(-1))
        self.register_buffer("t_fc", ((torch.arange(context_hours, context_hours + horizon) + 0.5)
                                      / T_SCALE).unsqueeze(-1))

    def _scores(self, q_lin, k_lin, tq, tk, heads):
        q = q_lin(self.emb(tq)).view(-1, heads, self.d_time).transpose(0, 1)   # [H, Q, d]
        k = k_lin(self.emb(tk)).view(-1, heads, self.d_time).transpose(0, 1)   # [H, K, d]
        return torch.softmax(q @ k.transpose(1, 2) / math.sqrt(self.d_time), -1)  # [H, Q, K]

    def forward(self, batch):
        c = self.c
        x, m, dl, s = batch["x"][:, :c], batch["m"][:, :c], batch["delta"][:, :c], batch["static"]
        b = x.shape[0]
        # per-variable masked softmax = unmasked softmax renormalised over observed times
        w = self._scores(self.q_enc, self.k_enc, self.t_ref, self.t_ctx, self.heads)     # [H, R, T]
        num = torch.einsum("hrt,btd->brhd", w, x * m)
        den = torch.einsum("hrt,btd->brhd", w, m)
        val = num / den.clamp_min(1e-6)
        r = val.shape[1]
        enc = torch.cat([val.reshape(b, r, -1), den.reshape(b, r, -1),
                         s.unsqueeze(1).expand(b, r, s.shape[-1])], -1)
        states, _ = self.gru(torch.relu(self.enc_in(enc)))                           # [B, R, 2h]
        a = self._scores(self.q_dec, self.k_dec, self.t_fc, self.t_ref, 1)[0]          # [H_fc, R]
        dec = torch.einsum("qr,brd->bqd", a, self.drop(states))                       # [B, H_fc, 2h]
        feats = [dec, s.unsqueeze(1).expand(b, self.h, s.shape[-1])]
        if self.locf_skip:
            last, pf = last_observed(x, m, dl)
            feats.append(pf.unsqueeze(1).expand(b, self.h, pf.shape[-1]))
        mu, logvar = self.head(torch.cat(feats, -1))
        if self.locf_skip:
            mu = mu + last.unsqueeze(1)
        return mu, logvar
