"""Sanity checks for forecast metrics."""
import numpy as np
import pytest

from icuwm.eval.metrics import (Forecast, aggregate, elementwise_scores, gaussian_crps,
                                mixture_nll, gaussian_nll, sample_crps)


def test_sample_crps_matches_closed_form():
    rng = np.random.default_rng(0)
    y = np.array([0.0, 1.0, -2.0])
    mu, sd = np.array([0.0, 0.5, 0.0]), np.array([1.0, 2.0, 0.5])
    samples = mu + sd * rng.standard_normal((200_000, 3))
    np.testing.assert_allclose(sample_crps(y, samples), gaussian_crps(y, mu, sd), rtol=0.02)


def test_mixture_with_identical_components_equals_gaussian():
    y = np.array([[0.3, -1.0]])
    mu, var = np.array([[0.0, 0.5]]), np.array([[1.0, 2.0]])
    cm, cv = np.repeat(mu[None], 5, 0), np.repeat(var[None], 5, 0)
    np.testing.assert_allclose(mixture_nll(y, cm, cv), gaussian_nll(y, mu, var), rtol=1e-6)
    fc = Forecast.from_mixture(cm, cv)
    np.testing.assert_allclose(fc.mean, mu)
    np.testing.assert_allclose(fc.var, var, rtol=1e-6)


@pytest.mark.parametrize("mixture", [False, True])
def test_coverage_is_calibrated_for_true_model(mixture):
    rng = np.random.default_rng(1)
    shape = (400, 6, 5)
    mu, var = rng.normal(size=shape), rng.uniform(0.5, 2.0, size=shape)
    y = mu + np.sqrt(var) * rng.standard_normal(shape)
    fc = (Forecast.from_mixture(np.repeat(mu[None], 8, 0), np.repeat(var[None], 8, 0))
          if mixture else Forecast(mu, var))
    sc = elementwise_scores(y, fc, n_per_comp=25)
    assert sc["cover50"].mean() == pytest.approx(0.5, abs=0.03)
    assert sc["cover90"].mean() == pytest.approx(0.9, abs=0.02)


def test_aggregate_ignores_unobserved_entries():
    y = np.zeros((2, 3, 2))
    mean = np.zeros_like(y)
    mean[0, 0, 0] = 100.0  # huge error on an unobserved entry
    mean[1, 2, 1] = 2.0    # error 2 on the only observed entry of variable 1
    mask = np.zeros_like(y)
    mask[:, :, 0] = 1
    mask[0, 0, 0] = 0
    mask[1, 2, 1] = 1
    df = aggregate(elementwise_scores(y, Forecast(mean, np.ones_like(y))), mask, ["a", "b"])
    get = lambda v, h, k: df[(df.variable == v) & (df.horizon == h) & (df.metric == k)].value.item()
    assert get("a", "all", "mae") == 0.0
    assert get("b", "all", "mae") == 2.0
    assert get("b", "all", "rmse") == 2.0
    assert get("all_micro", "all", "mae") == pytest.approx(2.0 / 6)
    assert get("all_macro", "all", "mae") == pytest.approx(1.0)
    assert get("all_micro", 3, "mae") == pytest.approx(2.0 / 3)
