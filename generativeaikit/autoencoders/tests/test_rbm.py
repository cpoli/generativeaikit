"""RBMs: exact partition functions at 16 visible units, FD gradients and CD-k."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.autoencoders.core.base import RBM
from generativeaikit.autoencoders.systems.rbm import (
    _hidden_free_energy,
    init_rbm,
    rbm_cd_gradient,
    rbm_exact_gradient,
    rbm_free_energy,
    rbm_gibbs,
    rbm_log_likelihood,
    rbm_log_partition,
    train_rbm,
)
from generativeaikit.autoencoders.utils.data import all_binary_states, bars_and_stripes
from generativeaikit.autoencoders.utils.linalg import logsumexp


def _brute_log_z(r: RBM) -> float:
    v = all_binary_states(r.n_visible)
    h = all_binary_states(r.n_hidden)
    neg_e = (
        np.einsum("ai,ij,bj->ab", v, r.weights, h)
        + (v @ r.visible_bias)[:, None]
        + (h @ r.hidden_bias)[None, :]
    )
    return float(logsumexp(neg_e.ravel()))


@pytest.mark.parametrize(("nv", "nh"), [(3, 5), (5, 3), (4, 4)])
def test_partition_function_matches_joint_enumeration(nv: int, nh: int) -> None:
    rng = np.random.default_rng(nv * 10 + nh)
    r = RBM(rng.normal(0, 1, (nv, nh)), rng.normal(0, 1, nv), rng.normal(0, 1, nh))
    assert abs(rbm_log_partition(r) - _brute_log_z(r)) < 1e-10


def test_both_free_energies_give_the_same_z_at_16_visible() -> None:
    rng = np.random.default_rng(0)
    r = RBM(rng.normal(0, 0.5, (16, 6)), rng.normal(0, 0.5, 16), rng.normal(0, 0.5, 6))
    by_h = logsumexp(-_hidden_free_energy(r, all_binary_states(6)))
    by_v = logsumexp(-rbm_free_energy(r, all_binary_states(16)))
    assert abs(by_h - by_v) < 1e-9
    assert abs(rbm_log_partition(r) - by_h) < 1e-12


@pytest.mark.parametrize(("nv", "nh"), [(4, 3), (3, 4)])
def test_exact_gradient_matches_finite_differences(nv: int, nh: int) -> None:
    rng = np.random.default_rng(1)
    r = RBM(rng.normal(0, 0.7, (nv, nh)), rng.normal(0, 0.5, nv), rng.normal(0, 0.5, nh))
    data = (rng.random((5, nv)) < 0.5) * 1.0
    g = rbm_exact_gradient(r, data)
    eps = 1e-6
    for field in ("weights", "visible_bias", "hidden_bias"):
        value = getattr(r, field)
        numeric = np.zeros_like(value)
        for idx in np.ndindex(value.shape):
            lls = []
            for sign in (1, -1):
                moved = value.copy()
                moved[idx] += sign * eps
                params = {f: getattr(r, f) for f in ("weights", "visible_bias", "hidden_bias")}
                params[field] = moved
                lls.append(rbm_log_likelihood(RBM(**params), data).mean())
            numeric[idx] = (lls[0] - lls[1]) / (2 * eps)
        assert np.allclose(numeric, getattr(g, field), atol=1e-7)


def test_long_chain_cd_approaches_the_exact_gradient() -> None:
    rng = np.random.default_rng(2)
    r = RBM(rng.normal(0, 1.5, (4, 3)), rng.normal(0, 0.3, 4), rng.normal(0, 0.3, 3))
    data = np.repeat(np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]), 4000, axis=0)
    exact = rbm_exact_gradient(r, data)
    cd, neg = rbm_cd_gradient(r, data, k=50, seed=0)
    assert neg.shape == data.shape
    assert np.abs(cd.weights - exact.weights).max() < 0.025
    cd1, _ = rbm_cd_gradient(r, data, k=1, seed=0)
    # With strong weights the chain mixes slowly, so CD-1 is visibly biased.
    assert np.abs(cd1.weights - exact.weights).max() > 0.06


def test_gibbs_stationary_distribution() -> None:
    rng = np.random.default_rng(3)
    r = RBM(rng.normal(0, 1, (3, 2)), rng.normal(0, 0.5, 3), rng.normal(0, 0.5, 2))
    v = rbm_gibbs(r, np.zeros((4000, 3)), k=20, seed=0)
    empirical = np.bincount((v @ np.array([4, 2, 1])).astype(int), minlength=8) / 4000
    exact = np.exp(rbm_log_likelihood(r, all_binary_states(3)))
    assert 0.5 * np.abs(empirical - exact).sum() < 0.03


@pytest.mark.parametrize("method", ["cd", "pcd", "exact"])
def test_training_on_bars_and_stripes_improves(method: str) -> None:
    data = bars_and_stripes(4)
    r = train_rbm(init_rbm(16, 8, seed=0), data, steps=500, lr=0.2, method=method, log_every=250)
    # From the near-uniform start (16 log 2 = 11.09 nats) towards log(1/30) = -3.40.
    assert r.log_likelihood[0] < -11.0 and r.log_likelihood[-1] > -7.5
    assert list(r.steps) == [0, 250, 500]


def test_init_and_validation() -> None:
    r = init_rbm(3, 2, visible_bias=np.array([0.1, 0.2, 0.3]), seed=0)
    assert np.allclose(r.visible_bias, [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="at most"):
        rbm_log_partition(init_rbm(21, 21))
    with pytest.raises(ValueError, match="method"):
        train_rbm(r, np.zeros((2, 3)), 1, method="x")
    with pytest.raises(ValueError, match="momentum"):
        train_rbm(r, np.zeros((2, 3)), 1, momentum=1.0)
