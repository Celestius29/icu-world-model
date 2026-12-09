"""Phase-0 infrastructure: atomic writes, prediction store, flat scoring, resumable training."""
import json

import numpy as np
import pytest
import torch

from icuwm.eval.metrics import Forecast, aggregate, elementwise_scores
from icuwm.eval.predstore import StoreWriter, gaussian_quantiles, load_store, mixture_quantiles
from icuwm.eval.score import aggregate_flat, flat_scores
from icuwm.utils.io import atomic_savez, atomic_write_json

N, H, D, S = 10, 4, 3, 8
NAMES = ["a", "b", "c"]


def test_atomic_writes_replace_and_leave_no_temp(tmp_path):
    p = tmp_path / "x.json"
    atomic_write_json(p, {"v": 1})
    atomic_write_json(p, {"v": np.float32(2.5), "a": np.arange(2)})
    assert json.load(open(p)) == {"v": 2.5, "a": [0, 1]}
    atomic_savez(tmp_path / "y.npz", a=np.ones(3))
    assert np.load(tmp_path / "y.npz")["a"].sum() == 3
    assert sorted(f.name for f in tmp_path.iterdir()) == ["x.json", "y.npz"]


def test_atomic_write_keeps_old_file_on_failure(tmp_path):
    p = tmp_path / "x.json"
    atomic_write_json(p, {"v": 1})
    with pytest.raises(TypeError):
        atomic_write_json(p, {"v": object()})
    assert json.load(open(p)) == {"v": 1}
    assert [f.name for f in tmp_path.iterdir()] == ["x.json"]


def _problem(seed=0):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal((N, H, D))
    m = (rng.random((N, H, D)) < 0.5).astype(np.float32)
    m[0, 0, :] = 1  # every variable observed at least once
    # float16-representable components so the store is lossless here
    cm = rng.standard_normal((S, N, H, D)).astype(np.float16).astype(np.float64)
    cv = (0.2 + rng.random((S, N, H, D))).astype(np.float16).astype(np.float64)
    return y, m, cm, cv


def _write(tmp_path, y, m, fc, chunk=3):
    w = StoreWriter(m, y, y * 10, np.arange(N), mixture=fc.is_mixture)
    rng = np.random.default_rng(0)
    for i in range(0, N, chunk):
        f = fc.subset(slice(i, i + chunk))
        q = (mixture_quantiles(f.comp_mean, f.comp_var, rng) if f.is_mixture
             else gaussian_quantiles(f.mean, f.var))
        w.add(i, f.mean, f.var, q, f.comp_mean, f.comp_var)
    path = tmp_path / "s.npz"
    w.save(path, {"model": "t", "chunk": chunk})
    return load_store(path)


def test_store_round_trip_mixture(tmp_path):
    y, m, cm, cv = _problem()
    fc = Forecast.from_mixture(cm, cv)
    st = _write(tmp_path, y, m, fc)
    obs = np.flatnonzero(m.reshape(-1))
    np.testing.assert_array_equal(st.cell_idx, obs)
    np.testing.assert_array_equal(st.y, y.reshape(-1)[obs])
    np.testing.assert_array_equal(st.comp_mean.astype(np.float64), cm.reshape(S, -1)[:, obs])
    np.testing.assert_array_equal(st.comp_var.astype(np.float64), cv.reshape(S, -1)[:, obs])
    np.testing.assert_allclose(st.mean, fc.mean, rtol=1e-6)
    assert st.meta["kind"] == "mixture" and st.shape == (N, H, D) and st.q.shape == (5, N, H, D)


def test_store_rejects_missing_chunk(tmp_path):
    y, m, cm, cv = _problem()
    w = StoreWriter(m, y, y, np.arange(N), mixture=False)
    w.add(0, y[:3], np.ones((3, H, D)), gaussian_quantiles(y[:3], np.ones((3, H, D))))
    with pytest.raises(ValueError):
        w.save(tmp_path / "s.npz", {})


def _dense_vs_flat(st, y, m, fc):
    dense = aggregate(elementwise_scores(y, fc), m, NAMES)
    _, hi, vi = st.cell_coords()
    flat = aggregate_flat(flat_scores(st), vi, hi, NAMES, H)
    key = ["variable", "horizon", "metric"]
    dense["horizon"], flat["horizon"] = dense.horizon.astype(str), flat.horizon.astype(str)
    return dense.merge(flat, on=key, suffixes=("_d", "_f"))


def test_flat_scores_equal_dense_gaussian(tmp_path):
    y, m, cm, _ = _problem()
    fc = Forecast(cm[0].astype(np.float32).astype(np.float64), np.full((N, H, D), 0.5))
    st = _write(tmp_path, y, m, fc)
    j = _dense_vs_flat(st, y, m, fc)
    assert len(j) == (6 * (D + H + 2))
    np.testing.assert_allclose(j.value_f, j.value_d, rtol=1e-6, atol=1e-9)


def test_flat_scores_equal_dense_mixture_exact_parts(tmp_path):
    y, m, cm, cv = _problem()
    fc = Forecast.from_mixture(cm, cv)
    st = _write(tmp_path, y, m, fc)
    j = _dense_vs_flat(st, y, m, fc)
    exact = j[j.metric.isin(["mae", "rmse", "nll", "nll_gauss"])]
    np.testing.assert_allclose(exact.value_f, exact.value_d, rtol=1e-6, atol=1e-9)
    mc = j[j.metric == "crps"]  # Monte Carlo: different draws, same estimand
    np.testing.assert_allclose(mc.value_f, mc.value_d, rtol=0.25)


def _tiny(n=48, seed=0):
    g = np.random.default_rng(seed)
    m = (g.random((n, 48, 37)) < 0.3).astype(np.float32)
    return {"values": (g.standard_normal((n, 48, 37)) * m).astype(np.float32), "mask": m,
            "delta": g.random((n, 48, 37)).astype(np.float32),
            "static": g.standard_normal((n, 12)).astype(np.float32),
            "y_death": (g.random(n) < 0.2).astype(np.float32)}


def _train(tmp_path, stop_after=None, epochs=3):
    from icuwm.data.dataset import ICUDataset
    from icuwm.models.registry import build_model
    from icuwm.train.loop import train
    from icuwm.train.utils import set_seed
    cfg = {"name": "t", "model": "gru",
           "model_args": {"horizon": 24, "hidden": 16, "layers": 1, "dropout": 0.1, "head_hidden": 16},
           "train": {"batch_size": 8, "eval_batch_size": 16, "lr": 1e-3, "epochs": epochs,
                     "patience": 10, "grad_clip": 1.0}}
    set_seed(0)
    model = build_model(cfg, 24)
    res = train(model, ICUDataset(_tiny()), ICUDataset(_tiny(16, 1)), cfg, tmp_path, torch.device("cpu"),
                seed=0, stop_after=stop_after)
    return model, res


def test_resume_matches_uninterrupted(tmp_path):
    a, _ = _train(tmp_path / "a")
    _, r = _train(tmp_path / "b", stop_after=1)
    assert r.get("interrupted")
    b, _ = _train(tmp_path / "b")          # fresh process state, resumes from last.pt
    for (k, va), vb in zip(a.state_dict().items(), b.state_dict().values()):
        torch.testing.assert_close(va, vb, rtol=0, atol=0, msg=k)
    la = (tmp_path / "a" / "train_log.csv").read_text().splitlines()
    lb = (tmp_path / "b" / "train_log.csv").read_text().splitlines()
    assert len(la) == len(lb) == 4
    strip = lambda rows: [r.rsplit(",", 1)[0] for r in rows]  # drop wall-clock column
    assert strip(la) == strip(lb)
