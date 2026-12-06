"""RK4, Hutchinson's trace estimator and continuous normalizing flows."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from generativeaikit import flows
from generativeaikit import neural as nn


def test_rk4_is_fourth_order_and_runs_backwards() -> None:
    def decay(s: tuple[nn.Tensor, ...], t: float) -> tuple[nn.Tensor, ...]:
        return (s[0] * -1.0,)

    errs = []
    for steps in (4, 8):
        (y,) = flows.rk4(decay, (nn.Tensor(np.ones(1)),), 0.0, 1.0, steps)
        errs.append(abs(y.item() - np.exp(-1.0)))
    assert 12 < errs[0] / errs[1] < 20  # 2^4 = 16
    (back,) = flows.rk4(decay, (nn.Tensor(np.array([np.exp(-1.0)])),), 1.0, 0.0, 32)
    assert abs(back.item() - 1.0) < 1e-8


def test_rademacher_signs_have_identity_second_moment() -> None:
    e = flows.rademacher((20000, 3), 0)
    assert set(np.unique(e)) == {-1.0, 1.0}
    assert np.allclose(e.T @ e / len(e), np.eye(3), atol=0.03)
    gen = np.random.default_rng(1)
    assert np.array_equal(
        flows.rademacher((4,), gen), flows.rademacher((4,), np.random.default_rng(1))
    )


def test_hutchinson_is_exactly_unbiased_over_all_sign_vectors() -> None:
    f = flows.TanhMLP([3, 16, 3], time=True, rng=0)
    x = np.random.default_rng(0).normal(size=(5, 3))
    exact = f.trace(nn.Tensor(x), 0.4).data
    signs = list(itertools.product([-1.0, 1.0], repeat=3))
    est = np.mean([flows.hutchinson_trace(f, x, 0.4, e).data for e in signs], axis=0)
    assert np.allclose(est, exact, atol=1e-12)


def test_hutchinson_with_gaussian_noise_is_unbiased_statistically() -> None:
    f = flows.TanhMLP([2, 8, 2], rng=1)
    x = np.zeros((1, 2))
    exact = f.trace(nn.Tensor(x)).item()
    eps = np.random.default_rng(0).normal(size=(4000, 2))
    est = flows.hutchinson_trace(f, np.repeat(x, 4000, 0), None, eps).data
    assert abs(est.mean() - exact) < 4 * est.std() / np.sqrt(len(est))


def test_cnf_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="trace"):
        flows.CNF(2, trace="skilling")
    with pytest.raises(ValueError, match="time"):
        flows.CNF(2, field=flows.TanhMLP([2, 4, 2]))


def test_cnf_wraps_a_given_field_and_matches_its_flow_map() -> None:
    field = flows.TanhMLP([2, 8, 2], time=True, rng=3)
    f = flows.CNF(2, field=field, steps=10)
    assert f.field is field
    z = np.random.default_rng(0).normal(size=(4, 2))
    (x,) = flows.rk4(lambda s, t: (field(s[0], t),), (nn.Tensor(z),), 0.0, 1.0, 10)
    assert np.allclose(f.inverse(z).data, x.data)


def test_cnf_hutchinson_log_det_averages_to_the_exact_one() -> None:
    exact = flows.CNF(2, hidden=[8], steps=8, rng=0)
    for p in exact.parameters():
        p.data[...] *= 3.0
    hutch = flows.CNF(2, hidden=[8], steps=8, trace="hutchinson", field=exact.field)
    x = np.full((3000, 2), 0.3)
    want = exact.log_det(x[:1]).item()
    est = hutch.log_det(x).data
    assert np.ptp(est) > 0  # it is a genuine estimator
    assert abs(est.mean() - want) < 4 * est.std() / np.sqrt(len(est))
    assert np.allclose(hutch.forward(x[:1]).data, exact.forward(x[:1]).data)
