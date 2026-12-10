"""Phase-1 baselines: GRU-D, DeepAR-style AR GRU, mTAN, deep ensemble."""
import numpy as np
import pytest
import torch

from icuwm.models.registry import build_model

B = 6
CFGS = {
    "grud": {"model": "grud", "model_args": {"hidden": 32, "head_hidden": 32}},
    "deepar": {"model": "deepar", "model_args": {"hidden": 32, "head_hidden": 32, "k_val": 4, "n_samples": 7}},
    "mtan": {"model": "mtan", "model_args": {"hidden": 32, "head_hidden": 32, "d_time": 8}},
}


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(B, 48, 37, generator=g) < 0.3).float()
    x = torch.randn(B, 48, 37, generator=g) * m
    return {"x": x, "m": m, "delta": torch.rand(B, 48, 37, generator=g) * 5,
            "static": torch.randn(B, 12, generator=g), "y": torch.zeros(B)}


def _forecast(model, batch):
    torch.manual_seed(0)
    with torch.no_grad():
        return model.forecast(batch)


@pytest.mark.parametrize("kind", list(CFGS))
def test_shapes_and_finite_loss(kind):
    torch.manual_seed(0)
    model = build_model(CFGS[kind])
    b = _batch()
    loss, _ = model.loss(b)
    loss.backward()
    assert torch.isfinite(loss)
    model.eval()
    a, v = _forecast(model, b)
    expect = (7, B, 24, 36) if kind == "deepar" else (B, 24, 36)
    assert a.shape == v.shape == expect and (v > 0).all() and torch.isfinite(a).all()
    s, n = model.val_score(b)
    assert torch.isfinite(s) and n > 0


@pytest.mark.parametrize("kind", list(CFGS))
def test_values_at_missing_entries_are_ignored(kind):
    torch.manual_seed(0)
    model = build_model(CFGS[kind]).eval()
    b = _batch()
    b2 = dict(b, x=b["x"] + 100.0 * (1 - b["m"]))      # garbage where m == 0
    for a1, a2 in zip(_forecast(model, b), _forecast(model, b2)):
        torch.testing.assert_close(a1, a2)


@pytest.mark.parametrize("kind", list(CFGS))
def test_forecast_does_not_see_forecast_window(kind):
    torch.manual_seed(0)
    model = build_model(CFGS[kind]).eval()
    b = _batch()
    b2 = {k: v.clone() for k, v in b.items()}
    b2["x"][:, 24:] = torch.randn(B, 24, 37)
    b2["m"][:, 24:] = 1.0
    b2["delta"][:, 24:] = 0.0
    for a1, a2 in zip(_forecast(model, b), _forecast(model, b2)):
        torch.testing.assert_close(a1, a2)


def test_grud_decay_parameters_get_gradients():
    model = build_model(CFGS["grud"])
    loss, _ = model.loss(_batch())
    loss.backward()
    assert model.enc.w_x.grad.abs().sum() > 0 and model.enc.b_x.grad.abs().sum() > 0


def test_ensemble_store_is_mixture_of_members(tmp_path):
    from icuwm.eval.predstore import StoreWriter, gaussian_quantiles, load_store, store_path
    from icuwm.models.ensemble import build_ensemble_store
    rng = np.random.default_rng(0)
    n, h, d = 5, 4, 3
    m = (rng.random((n, h, d)) < 0.6).astype(np.float32)
    y = rng.standard_normal((n, h, d))
    means, vars_ = [], []
    for s in range(3):
        mu, var = rng.standard_normal((n, h, d)), 0.5 + rng.random((n, h, d))
        w = StoreWriter(m, y, y, np.arange(n), mixture=False)
        w.add(0, mu, var, gaussian_quantiles(mu, var))
        w.save(store_path(tmp_path, "g", s, "val"), {})
        means.append(mu.astype(np.float32).astype(np.float64))
        vars_.append(var.astype(np.float32).astype(np.float64))
    out = tmp_path / "ens.npz"
    build_ensemble_store("g", [0, 1, 2], "val", tmp_path, out, {}, n_per_comp=10, chunk=2)
    st = load_store(out)
    cm, cv = np.stack(means), np.stack(vars_)
    mix_mean = cm.mean(0)
    mix_var = (cv + cm ** 2).mean(0) - mix_mean ** 2
    np.testing.assert_allclose(st.mean, mix_mean, rtol=1e-5)
    np.testing.assert_allclose(st.var, mix_var, rtol=1e-5)
    assert st.comp_mean.shape == (3, int(m.sum())) and st.meta["score_n_per_comp"] == 10
    np.testing.assert_allclose(st.comp_mean.astype(np.float64), cm.reshape(3, -1)[:, st.cell_idx], atol=2e-3)
