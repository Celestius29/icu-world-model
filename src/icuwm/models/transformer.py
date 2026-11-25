"""Transformer forecaster: encoder over 24 hourly tokens (+ static token), decoder with
24 learned query tokens (one per forecast hour) cross-attending to the context."""
from __future__ import annotations

import torch
from torch import nn

from ..train.losses import masked_gaussian_nll
from .heads import GaussianHead
from .inputs import INPUT_DIM, N_PERSIST, N_TARGETS, last_observed, make_inputs, target_slice


class TransformerForecaster(nn.Module):
    def __init__(self, static_dim: int, context_hours: int = 24, horizon: int = 24,
                 d_model: int = 128, heads: int = 4, enc_layers: int = 2, dec_layers: int = 2,
                 ff: int = 256, dropout: float = 0.1, head_hidden: int = 128, locf_skip: bool = True):
        super().__init__()
        self.c, self.h, self.locf_skip = context_hours, horizon, locf_skip
        self.inp = nn.Linear(INPUT_DIM, d_model)
        self.static_tok = nn.Linear(static_dim, d_model)
        self.pos = nn.Parameter(torch.randn(context_hours + horizon, d_model) * 0.02)
        self.query = nn.Parameter(torch.randn(horizon, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
        dec = nn.TransformerDecoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        extra = N_PERSIST if locf_skip else 0
        self.head = GaussianHead(d_model + extra, (N_TARGETS,), hidden=head_hidden)

    def forward(self, batch):
        c, b = self.c, batch["x"].shape[0]
        x, m, dl = batch["x"][:, :c], batch["m"][:, :c], batch["delta"][:, :c]
        tok = self.inp(make_inputs(x, m, dl)) + self.pos[:c]
        mem = self.encoder(torch.cat([self.static_tok(batch["static"]).unsqueeze(1), tok], 1))
        q = (self.query + self.pos[c:c + self.h]).unsqueeze(0).expand(b, -1, -1)
        out = self.decoder(q, mem)                                   # [B, H, d]
        if not self.locf_skip:
            return self.head(out)
        last, feats = last_observed(x, m, dl)
        mu, logvar = self.head(torch.cat([out, feats.unsqueeze(1).expand(-1, self.h, -1)], -1))
        return mu + last.unsqueeze(1), logvar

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
