"""RSSM observation-memory checks: no leakage of x_t into its own decoding, frozen rollout."""
import torch

from icuwm.models.inputs import N_TARGETS, target_slice
from icuwm.models.rssm import RSSM


def _batch(b=3, t=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(b, t, 37, generator=g) < 0.3).float()
    x = torch.randn(b, t, 37, generator=g) * m
    delta = torch.zeros_like(m)
    return {"x": x, "m": m, "delta": delta, "static": torch.zeros(b, 12), "y": torch.zeros(b)}


def test_memory_excludes_current_hour_and_tracks_last_value():
    torch.manual_seed(0)
    model = RSSM(12, deter=16, stoch=4, hidden=16, embed=16).eval()
    batch = _batch()
    post = model.filter(batch, 48)
    t = 10
    perturbed = {k: v.clone() for k, v in batch.items()}
    perturbed["x"][:, t] += 5.0
    perturbed["m"][:, t] = 1.0
    torch.manual_seed(0)
    post2 = model.filter(perturbed, 48)
    # l_{t-1} used to decode hour t is unchanged by hour t's observations ...
    assert torch.equal(post["lfeat"][:, t], post2["lfeat"][:, t])
    # ... but the memory after hour t holds them, with age 0
    assert torch.allclose(post2["last"][:, t], target_slice(perturbed["x"][:, t]))
    assert torch.all(post2["age"][:, t] == 0) and torch.all(post2["has"][:, t] == 1)
    # age after hour 47 = hours since the last observation (47 - t_last), or 48 if never seen
    mt = target_slice(batch["m"])[0]
    for d in range(N_TARGETS):
        obs = torch.nonzero(mt[:, d]).flatten()
        expected = 48 if len(obs) == 0 else 47 - int(obs[-1])
        assert post["age"][0, 47, d] == expected


def test_forecast_shapes_and_positive_variance():
    torch.manual_seed(0)
    model = RSSM(12, deter=16, stoch=4, hidden=16, embed=16, n_samples=5).eval()
    mu, var = model.forecast(_batch())
    assert mu.shape == var.shape == (5, 3, 24, N_TARGETS)
    assert torch.all(var > 0)


def test_ablation_flags():
    """mem_offset=False drops the 'last +' anchor; lambda_open=0 gives the open-loop term no gradient."""
    batch = _batch()
    torch.manual_seed(0)
    base = RSSM(12, deter=16, stoch=4, hidden=16, embed=16)
    torch.manual_seed(0)
    inp = RSSM(12, deter=16, stoch=4, hidden=16, embed=16, mem_offset=False)
    h, z = torch.zeros(3, 16), torch.zeros(3, 4)
    lfeat = torch.cat([torch.full((3, N_TARGETS), 2.0), torch.ones(3, N_TARGETS),
                       torch.zeros(3, N_TARGETS)], -1)
    mu_b, _ = base._decode(h, z, lfeat)
    mu_i, _ = inp._decode(h, z, lfeat)
    assert torch.allclose(mu_b - mu_i, torch.full_like(mu_b, 2.0))   # same weights, minus the anchor

    torch.manual_seed(0)
    no_open = RSSM(12, deter=16, stoch=4, hidden=16, embed=16, lambda_open=0.0)
    no_open.set_epoch(20)
    loss, logs = no_open.loss(batch)
    assert torch.isfinite(loss) and torch.isfinite(logs["open_nll"])
    assert not logs["open_nll"].requires_grad
    loss.backward()
