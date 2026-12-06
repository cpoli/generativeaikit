"""Boltzmann machines: exact enumeration against hand formulas, FD and sampling."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.autoencoders.core.base import BoltzmannMachine
from generativeaikit.autoencoders.systems.boltzmann import (
    boltzmann_energy,
    boltzmann_gradient,
    boltzmann_log_likelihood,
    boltzmann_log_partition,
    boltzmann_machine,
    conditional_marginals,
    encoder_mask,
    gibbs_sample,
    train_boltzmann,
)
from generativeaikit.autoencoders.utils.data import all_binary_states, encoder_patterns


def test_two_unit_partition_function_closed_form() -> None:
    w, b1, b2 = 0.7, -0.3, 0.4
    m = BoltzmannMachine(
        np.array([[0.0, w], [w, 0.0]]), np.array([b1, b2]), 2, ~np.eye(2, dtype=bool)
    )
    z = 1 + np.exp(b1) + np.exp(b2) + np.exp(b1 + b2 + w)
    assert abs(boltzmann_log_partition(m) - np.log(z)) < 1e-12
    # One visible unit, one hidden: p(v=1) = (e^b1 + e^(b1+b2+w)) / Z.
    m1 = BoltzmannMachine(m.weights, m.bias, 1, m.mask)
    lp = boltzmann_log_likelihood(m1, np.array([[1.0]]))[0]
    assert abs(np.exp(lp) - (np.exp(b1) + np.exp(b1 + b2 + w)) / z) < 1e-12


def test_log_likelihood_normalises() -> None:
    m = boltzmann_machine(4, 2, scale=1.0, seed=1)
    total = np.exp(boltzmann_log_likelihood(m, all_binary_states(4))).sum()
    assert abs(total - 1.0) < 1e-12


def _perturbed(m: BoltzmannMachine, i: int, j: int, eps: float) -> BoltzmannMachine:
    w, b = m.weights.copy(), m.bias.copy()
    if i == j:
        b[i] += eps
    else:
        w[i, j] += eps
        w[j, i] += eps
    return BoltzmannMachine(w, b, m.n_visible, m.mask)


def test_gradient_matches_finite_differences() -> None:
    m = boltzmann_machine(3, 2, scale=0.8, seed=2)
    m = BoltzmannMachine(m.weights, np.array([0.1, -0.2, 0.3, 0.0, -0.1]), 3, m.mask)
    data = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    gw, gb = boltzmann_gradient(m, data)
    eps = 1e-6
    for i in range(5):
        for j in range(i, 5):
            up = boltzmann_log_likelihood(_perturbed(m, i, j, eps), data).mean()
            down = boltzmann_log_likelihood(_perturbed(m, i, j, -eps), data).mean()
            numeric = (up - down) / (2 * eps)
            analytic = gb[i] if i == j else gw[i, j]
            assert abs(numeric - analytic) < 1e-7
    assert np.allclose(gw, gw.T)


def test_mask_blocks_learning_and_encoder_mask_shape() -> None:
    mask = encoder_mask(4, 2)
    assert mask.shape == (10, 10)
    assert not mask[:4, 4:8].any()
    assert mask[:4, 8:].all() and mask[8, 9]
    m = boltzmann_machine(8, 2, mask=mask, seed=0)
    gw, _ = boltzmann_gradient(m, encoder_patterns(4))
    assert (gw[~mask] == 0).all() and (m.weights[~mask] == 0).all()


def test_gibbs_matches_exact_distribution() -> None:
    m = boltzmann_machine(3, 0, scale=1.0, seed=3)
    s = gibbs_sample(m, 4000, 20, seed=0)
    codes = (s @ np.array([4, 2, 1])).astype(int)
    empirical = np.bincount(codes, minlength=8) / len(codes)
    exact = np.exp(boltzmann_log_likelihood(m, all_binary_states(3)))
    assert 0.5 * np.abs(empirical - exact).sum() < 0.03


def test_clamped_gibbs_and_annealing() -> None:
    m = boltzmann_machine(2, 2, seed=0)
    clamp = np.array([[1.0, 0.0], [0.0, 1.0]])
    s = gibbs_sample(m, 2, 3, temperatures=np.array([4.0, 2.0, 1.0]), clamp=clamp, seed=1)
    assert np.array_equal(s[:, :2], clamp)
    with pytest.raises(ValueError, match="positive"):
        gibbs_sample(m, 2, 2, temperatures=np.array([1.0, 0.0]))


def test_conditional_marginals_match_bayes() -> None:
    m = boltzmann_machine(3, 1, scale=1.0, seed=4)
    v = np.array([[1.0, 0.0, 0.0]])
    known = np.array([True, False, False])
    p = conditional_marginals(m, v, known)
    full = all_binary_states(3)
    joint = np.exp(boltzmann_log_likelihood(m, full))
    cond = joint[full[:, 0] == 1] / joint[full[:, 0] == 1].sum()
    assert np.allclose(p[0], cond @ full[full[:, 0] == 1])


def test_encoder_learns_through_the_bottleneck() -> None:
    patterns = encoder_patterns(4)
    m = boltzmann_machine(8, 2, mask=encoder_mask(4, 2), scale=0.5, seed=1)
    r = train_boltzmann(m, patterns, steps=300, lr=1.0, log_every=100)
    # The optimum is log(1/4): four equally likely patterns, each reproduced exactly.
    assert np.log(0.25) - 0.15 < r.log_likelihood[-1] < np.log(0.25)
    known = np.r_[np.ones(4, bool), np.zeros(4, bool)]
    p = conditional_marginals(r.machine, patterns, known)[:, 4:]
    assert (np.diag(p) > 0.9).all()


def test_gibbs_training_improves() -> None:
    data = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    r = train_boltzmann(
        boltzmann_machine(3, 1, seed=0),
        data,
        steps=30,
        lr=0.3,
        method="gibbs",
        sweeps=3,
        n_samples=100,
        log_every=30,
        seed=0,
    )
    assert r.log_likelihood[-1] > r.log_likelihood[0]
    assert list(r.steps) == [0, 30]


def test_validation() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        boltzmann_machine(2, 0, mask=np.array([[False, True], [False, False]]))
    with pytest.raises(ValueError, match="at most"):
        boltzmann_log_partition(boltzmann_machine(21, 0))
    with pytest.raises(ValueError, match="method"):
        train_boltzmann(boltzmann_machine(2, 0), np.zeros((1, 2)), 1, method="x")
    with pytest.raises(ValueError, match="shape"):
        boltzmann_energy(boltzmann_machine(2, 0), np.zeros((1, 3)))
