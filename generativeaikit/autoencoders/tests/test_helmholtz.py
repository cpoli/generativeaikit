"""Helmholtz machines: exact normalisation, delta rules as gradients, and wake-sleep."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.autoencoders.core.base import HelmholtzMachine
from generativeaikit.autoencoders.systems.helmholtz import (
    _log_joint,
    _log_recognition,
    _sleep_gradient,
    _wake_gradient,
    helmholtz_log_likelihood,
    helmholtz_recognize,
    helmholtz_sample,
    init_helmholtz,
    wake_sleep,
)
from generativeaikit.autoencoders.utils.data import all_binary_states, bars, bars_distribution


def test_one_hidden_unit_closed_form() -> None:
    # p(v) = sum_h p(h) p(v | h) with a single top unit, written out by hand.
    m = init_helmholtz((2, 1), scale=1.0, seed=0)
    v = all_binary_states(2)
    g, b, t = m.generative_weights[0][:, 0], m.generative_bias[0], m.top_bias[0]
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    expect = np.zeros(4)
    for h, ph in ((0, 1 - sig(t)), (1, sig(t))):
        pv = sig(g * h + b)
        expect += ph * np.prod(np.where(v == 1, pv, 1 - pv), axis=1)
    assert np.allclose(np.exp(helmholtz_log_likelihood(m, v)), expect)


def test_three_layers_normalise() -> None:
    m = init_helmholtz((4, 3, 2), scale=1.5, seed=1)
    assert abs(np.exp(helmholtz_log_likelihood(m, all_binary_states(4))).sum() - 1) < 1e-12


def _perturb(m: HelmholtzMachine, field: str, index: int, delta: float) -> HelmholtzMachine:
    values = getattr(m, field)
    if field == "top_bias":
        new = values.copy()
        new.flat[index] += delta
        return HelmholtzMachine(**{**m.__dict__, field: new})
    first = values[0].copy()
    first.flat[index] += delta
    return HelmholtzMachine(**{**m.__dict__, field: (first, *values[1:])})


def test_wake_and_sleep_rules_are_exact_gradients() -> None:
    m = init_helmholtz((4, 3, 2), scale=1.0, seed=2)
    layers = helmholtz_sample(m, 6, seed=3)
    gw, gb, gt = _wake_gradient(m, layers)
    rw, rb = _sleep_gradient(m, layers)
    eps = 1e-6
    checks = [("generative_weights", gw[0], _log_joint), ("generative_bias", gb[0], _log_joint),
              ("top_bias", gt, _log_joint), ("recognition_weights", rw[0], _log_recognition),
              ("recognition_bias", rb[0], _log_recognition)]  # fmt: skip
    for field, analytic, fn in checks:
        for i in range(analytic.size):
            up = fn(_perturb(m, field, i, eps), layers).mean()
            down = fn(_perturb(m, field, i, -eps), layers).mean()
            assert abs((up - down) / (2 * eps) - analytic.flat[i]) < 1e-7


def test_wake_sleep_learns_the_bars() -> None:
    target = bars_distribution(3)
    r = wake_sleep(init_helmholtz((9, 6, 1), seed=0), bars(2000, size=3, seed=0), steps=2000,
                   lr=0.2, target=target, log_every=1000, seed=0)  # fmt: skip
    assert r.steps.tolist() == [0, 1000, 2000]
    assert r.kl_bits[0] > 6.0 and r.kl_bits[-1] < 2.5
    # KL is nonnegative, so the model can never beat the data entropy.
    assert (r.kl_bits > 0).all()


def test_empirical_target_and_samplers() -> None:
    data = bars(200, size=3, seed=1)
    r = wake_sleep(init_helmholtz((9, 4, 1), seed=0), data, steps=5, log_every=5)
    assert r.kl_bits.shape == (2,) and (r.kl_bits > 0).all()
    up = helmholtz_recognize(r.machine, data[:3], seed=0)
    assert [x.shape for x in up] == [(3, 9), (3, 4), (3, 1)]
    assert set(np.unique(np.concatenate([x.ravel() for x in up]))) <= {0.0, 1.0}


def test_validation() -> None:
    with pytest.raises(ValueError, match="at least one hidden"):
        init_helmholtz((4,))
    with pytest.raises(ValueError, match="at most"):
        helmholtz_log_likelihood(init_helmholtz((2, 21)), np.zeros((1, 2)))
