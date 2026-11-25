"""End-to-end GRU mortality classifier on the first `context_hours` hours (baseline)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .gru import GRUEncoder
from .heads import mlp


class GRUClassifier(nn.Module):
    def __init__(self, static_dim: int, context_hours: int = 24, hidden: int = 64,
                 layers: int = 1, dropout: float = 0.2, pos_weight: float = 1.0):
        super().__init__()
        self.c = context_hours
        self.enc = GRUEncoder(static_dim, hidden, layers, dropout)
        self.drop = nn.Dropout(dropout)
        self.head = mlp(hidden + static_dim, hidden, 1, layers=2)
        self.register_buffer("pos_weight", torch.tensor(pos_weight))

    def forward(self, batch):
        c = self.c
        _, h = self.enc(batch["x"][:, :c], batch["m"][:, :c], batch["delta"][:, :c], batch["static"])
        return self.head(self.drop(torch.cat([h, batch["static"]], -1))).squeeze(-1)

    def loss(self, batch):
        bce = F.binary_cross_entropy_with_logits(self(batch), batch["y"], pos_weight=self.pos_weight)
        return bce, {"bce": bce.detach()}

    def val_score(self, batch):
        bce = F.binary_cross_entropy_with_logits(self(batch), batch["y"], reduction="sum")
        return bce, batch["y"].numel()

    @torch.no_grad()
    def predict_proba(self, batch):
        return torch.sigmoid(self(batch))
