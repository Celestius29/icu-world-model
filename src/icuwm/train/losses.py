"""Masked likelihood and KL terms."""
from __future__ import annotations

import math

import torch

LOG2PI = math.log(2 * math.pi)


def gaussian_nll_elem(y, mu, logvar):
    return 0.5 * (LOG2PI + logvar + (y - mu) ** 2 * torch.exp(-logvar))


def masked_gaussian_nll(y, mu, logvar, m):
    """Mean Gaussian NLL over observed entries (m == 1)."""
    return (gaussian_nll_elem(y, mu, logvar) * m).sum() / m.sum().clamp_min(1.0)


def kl_diag_gauss(mu_q, logvar_q, mu_p, logvar_p):
    """KL(q || p) for diagonal Gaussians, summed over the last dim."""
    return 0.5 * (logvar_p - logvar_q
                  + (torch.exp(logvar_q) + (mu_q - mu_p) ** 2) * torch.exp(-logvar_p)
                  - 1.0).sum(-1)
