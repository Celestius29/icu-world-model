"""RSSM-style variational latent dynamics model for irregular, masked ICU time series.

State s_t = (h_t, z_t): h_t deterministic (GRUCell), z_t stochastic (diagonal Gaussian).

    h_t       = GRUCell([z_{t-1}, a_{t-1}], h_{t-1})          (h_{-1} = f(static), z_{-1} = 0)
    prior     p(z_t | h_t)
    posterior q(z_t | h_t, e_t),   e_t = Embed([x_t * m_t, m_t, delta_t])
    decoder   p(x_t | h_t, z_t, l_{t-1}) = N(mu, diag sigma^2) on the 36 target variables,
              likelihood counted on observed entries only.

Observation memory l_t (``persist_state``, default on): per target variable the last
observed value, a has-value flag and its age. It is part of the Markov state:
    filtering:  l_t = update(l_{t-1}, x_t, m_t)   (deterministic; decoder at t sees l_{t-1},
                                                    so it never sees x_t itself)
    rollout:    l_t = (last, has, age + 1)          (no observations -> only age grows)
The decoder mean is last + learned offset. With persist_state=False the decoder sees
(h_t, z_t) only (the "rssm_latent" ablation).

Training loss (per observed entry, minimised):
    filtering ELBO over all 48 hours:  sum_t [ -log p(x_t|s_t) * m_t ] + beta * sum_t KL_t
        KL_t with KL balancing (alpha) and free nats per step
  + lambda_open * open-loop forecast NLL: filter hours [0, C), roll the prior K times for
        hours [C, 48) and score the K-component mixture on observed targets.

Forecast: filter [0, C), draw S posterior samples of z_{C-1}, roll the prior S times;
each rollout yields a Gaussian per entry -> S-component mixture.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..data.variables import VAR_INDEX
from ..train.losses import gaussian_nll_elem, kl_diag_gauss
from .heads import GaussianHead, mlp
from .inputs import DELTA_SCALE, INPUT_DIM, N_PERSIST, N_TARGETS, make_inputs, target_slice

MIN_STD = 0.1


def _dist(raw):
    mu, s = raw.chunk(2, -1)
    std = F.softplus(s) + MIN_STD
    return mu, 2 * torch.log(std)


def _sample(mu, logvar):
    return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)


class RSSM(nn.Module):
    def __init__(self, static_dim: int, context_hours: int = 24, horizon: int = 24,
                 deter: int = 128, stoch: int = 32, hidden: int = 128, embed: int = 128,
                 beta: float = 1.0, beta_warmup_epochs: int = 10, free_nats: float = 1.0,
                 kl_balance: float = 0.8, lambda_open: float = 1.0, k_train: int = 4,
                 k_val: int = 16, n_samples: int = 100, use_mechvent_action: bool = False,
                 persist_state: bool = True, mem_offset: bool = True):
        super().__init__()
        self.c, self.h = context_hours, horizon
        self.deter, self.stoch = deter, stoch
        self.beta, self.beta_warmup, self.free_nats = beta, beta_warmup_epochs, free_nats
        self.kl_balance, self.lambda_open = kl_balance, lambda_open
        self.k_train, self.k_val, self.n_samples = k_train, k_val, n_samples
        self.use_action = use_mechvent_action
        self.act_dim = 1 if use_mechvent_action else 0
        self._beta_now = beta if beta_warmup_epochs == 0 else 0.0

        self.init_h = mlp(static_dim, hidden, deter, layers=2)
        self.img_in = nn.Sequential(nn.Linear(stoch + self.act_dim, hidden), nn.ELU())
        self.cell = nn.GRUCell(hidden, deter)
        self.prior_net = mlp(deter, hidden, 2 * stoch, layers=2)
        self.embed = mlp(INPUT_DIM, hidden, embed, layers=2)
        self.post_net = mlp(deter + embed, hidden, 2 * stoch, layers=2)
        self.persist = persist_state
        self.mem_offset = mem_offset   # False: memory is a decoder input only (ablation)
        extra = N_PERSIST if persist_state else 0
        self.decoder = GaussianHead(deter + stoch + extra, (N_TARGETS,), hidden=hidden)

    # ---- observation memory l_t (persist_state) ---------------------------------------
    @staticmethod
    def _mem_feats(last, has, age):
        return torch.cat([last, has, age / DELTA_SCALE], -1)

    def _decode(self, h, z, lfeat):
        """p(x_t | h_t, z_t[, l_{t-1}]). With memory: mean = last value + learned offset
        (or, with mem_offset=False, the memory is only an input to the decoder MLP)."""
        if not self.persist:
            return self.decoder(torch.cat([h, z], -1))
        mu, lv = self.decoder(torch.cat([h, z, lfeat], -1))
        if not self.mem_offset:
            return mu, lv
        return mu + lfeat[..., :N_TARGETS], lv

    # ---- schedule -----------------------------------------------------------------
    def set_epoch(self, epoch: int):
        w = 1.0 if self.beta_warmup == 0 else min(1.0, epoch / self.beta_warmup)
        self._beta_now = self.beta * w

    # ---- core -----------------------------------------------------------------------
    def _actions(self, batch):
        b, t = batch["x"].shape[:2]
        if not self.use_action:
            return batch["x"].new_zeros(b, t, 0)
        return batch["m"][..., VAR_INDEX["MechVent"]:VAR_INDEX["MechVent"] + 1]

    def _img_step(self, h, z, a):
        h = self.cell(self.img_in(torch.cat([z, a], -1)), h)
        return h, _dist(self.prior_net(h))

    def filter(self, batch, steps: int):
        """Posterior filtering over hours [0, steps). Returns stacked tensors [B, steps, .]."""
        x, m, dl, s = batch["x"], batch["m"], batch["delta"], batch["static"]
        e = self.embed(make_inputs(x[:, :steps], m[:, :steps], dl[:, :steps]))
        a = self._actions(batch)
        h = torch.tanh(self.init_h(s))
        z = x.new_zeros(x.shape[0], self.stoch)
        a_prev = a.new_zeros(x.shape[0], self.act_dim)
        xt_all, mt_all = target_slice(x), target_slice(m)
        # observation memory: last value / has-value / age, updated *after* decoding hour t
        last = x.new_zeros(x.shape[0], N_TARGETS)
        has, age = torch.zeros_like(last), torch.zeros_like(last)
        keys = ("h", "z", "pm", "plv", "qm", "qlv", "lfeat", "last", "has", "age")
        out = {k: [] for k in keys}
        for t in range(steps):
            h, (pm, plv) = self._img_step(h, z, a_prev)
            qm, qlv = _dist(self.post_net(torch.cat([h, e[:, t]], -1)))
            z = _sample(qm, qlv)
            age = age + 1.0
            lfeat = self._mem_feats(last, has, age)          # l_{t-1}: excludes hour t
            obs = mt_all[:, t] > 0
            last = torch.where(obs, xt_all[:, t], last)
            has = torch.where(obs, torch.ones_like(has), has)
            age = torch.where(obs, torch.zeros_like(age), age)
            for k, v in zip(keys, (h, z, pm, plv, qm, qlv, lfeat, last, has, age)):
                out[k].append(v)
            a_prev = a[:, t]
        return {k: torch.stack(v, 1) for k, v in out.items()}

    def rollout(self, h, z, actions, steps: int, mem):
        """Open-loop prior rollout from (h, z, l) for `steps` hours -> decoder (mu, logvar).
        The memory l = (last, has, age) is not updated (no observations); only age grows."""
        last, has, age = mem
        mus, lvs = [], []
        a_prev = actions[:, 0] if actions.shape[1] else actions.new_zeros(h.shape[0], 0)
        for t in range(steps):
            h, (pm, plv) = self._img_step(h, z, a_prev)
            z = _sample(pm, plv)
            age = age + 1.0
            mu, lv = self._decode(h, z, self._mem_feats(last, has, age))
            mus.append(mu)
            lvs.append(lv)
            if actions.shape[1] > t + 1:
                a_prev = actions[:, t + 1]
        return torch.stack(mus, 1), torch.stack(lvs, 1)

    def _open_loop(self, batch, post, k: int):
        """K-sample prior rollouts for the forecast window. Returns mu, logvar [K, B, H, D]."""
        c, b = self.c, batch["x"].shape[0]
        h0 = post["h"][:, c - 1].repeat(k, 1)  # tiled as [k0: b0..bB, k1: b0..bB, ...]
        # independent posterior sample of z_{C-1} per rollout
        z0 = _sample(post["qm"][:, c - 1].repeat(k, 1), post["qlv"][:, c - 1].repeat(k, 1))
        # actions for hours [C-1, C+H-1): a_{t-1} drives step t
        acts = self._actions(batch)[:, c - 1:c - 1 + self.h].repeat(k, 1, 1)
        mem = tuple(post[n][:, c - 1].repeat(k, 1) for n in ("last", "has", "age"))
        mu, lv = self.rollout(h0, z0, acts, self.h, mem)
        return mu.view(k, b, self.h, -1), lv.view(k, b, self.h, -1)

    def _mixture_nll_sum(self, y, m, mu, lv):
        """Sum over observed entries of -log (1/K) sum_k N(y; mu_k, var_k)."""
        ll = -gaussian_nll_elem(y.unsqueeze(0), mu, lv)
        nll = -(torch.logsumexp(ll, 0) - math.log(mu.shape[0]))
        return (nll * m).sum()

    def _targets(self, batch, t0, t1):
        return target_slice(batch["x"][:, t0:t1]), target_slice(batch["m"][:, t0:t1])

    # ---- training -------------------------------------------------------------------
    def loss(self, batch):
        T = batch["x"].shape[1]
        post = self.filter(batch, T)
        y, m = self._targets(batch, 0, T)
        n_obs = m.sum().clamp_min(1.0)

        mu, lv = self._decode(post["h"], post["z"], post["lfeat"])
        recon = (gaussian_nll_elem(y, mu, lv) * m).sum()

        a = self.kl_balance
        sg = lambda t: t.detach()  # noqa: E731
        kl_lhs = kl_diag_gauss(sg(post["qm"]), sg(post["qlv"]), post["pm"], post["plv"])
        kl_rhs = kl_diag_gauss(post["qm"], post["qlv"], sg(post["pm"]), sg(post["plv"]))
        kl_raw = kl_diag_gauss(post["qm"], post["qlv"], post["pm"], post["plv"])
        kl = (a * kl_lhs.clamp_min(self.free_nats) + (1 - a) * kl_rhs.clamp_min(self.free_nats)).sum()

        yf, mf = self._targets(batch, self.c, self.c + self.h)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.lambda_open > 0):
            mu_o, lv_o = self._open_loop(batch, post, self.k_train)   # logged even if unweighted
            open_nll = self._mixture_nll_sum(yf, mf, mu_o, lv_o)
        n_f = mf.sum().clamp_min(1.0)

        loss = (recon + self._beta_now * kl) / n_obs + self.lambda_open * open_nll / n_f
        logs = {"loss": loss.detach(), "recon_nll": (recon / n_obs).detach(),
                "kl_per_step": (kl_raw.mean()).detach(), "open_nll": (open_nll / n_f).detach(),
                "beta": torch.tensor(self._beta_now)}
        return loss, logs

    @torch.no_grad()
    def val_score(self, batch):
        """Open-loop forecast mixture NLL on observed target entries (matches evaluation)."""
        post = self.filter(batch, self.c)
        yf, mf = self._targets(batch, self.c, self.c + self.h)
        mu, lv = self._open_loop(batch, post, self.k_val)
        return self._mixture_nll_sum(yf, mf, mu, lv), mf.sum()

    # ---- inference --------------------------------------------------------------------
    @torch.no_grad()
    def forecast(self, batch, n_samples: int | None = None):
        """Returns comp_mean, comp_var of shape [S, B, H, 36]."""
        s = n_samples or self.n_samples
        post = self.filter(batch, self.c)
        mu, lv = self._open_loop(batch, post, s)
        return mu, lv.exp()

    @torch.no_grad()
    def encode(self, batch, hours: int | None = None):
        """Deterministic summary of the first `hours` hours: [h_{t}, E_q z_{t}]."""
        t = hours or self.c
        post = self.filter(batch, t)
        return torch.cat([post["h"][:, t - 1], post["qm"][:, t - 1]], -1)

    @torch.no_grad()
    def encode_state(self, batch, hours: int | None = None):
        """Full Markov state after `hours` hours: [h_t, E_q z_t, l_t] (l only if persist_state)."""
        t = hours or self.c
        post = self.filter(batch, t)
        parts = [post["h"][:, t - 1], post["qm"][:, t - 1]]
        if self.persist:
            parts.append(self._mem_feats(post["last"][:, t - 1], post["has"][:, t - 1],
                                         post["age"][:, t - 1]))
        return torch.cat(parts, -1)
