"""Invertible residual networks and rational-quadratic splines."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import flows
from generativeaikit import neural as nn


def test_power_series_converges_to_log_det_for_contractions() -> None:
    gen = np.random.default_rng(0)
    A = gen.normal(size=(4, 3, 3))
    A *= 0.6 / np.linalg.norm(A, 2, axis=(1, 2))[:, None, None]
    want = np.linalg.slogdet(np.eye(3) + A)[1]
    got = flows.power_series_log_det(nn.Tensor(A), 80).data
    assert np.allclose(got, want, atol=1e-12)
    err1 = np.abs(flows.power_series_log_det(nn.Tensor(A), 5).data - want).max()
    err2 = np.abs(flows.power_series_log_det(nn.Tensor(A), 10).data - want).max()
    assert err2 < err1 < 0.6**6 * 3


@pytest.mark.parametrize("c", [0.0, 1.0, 1.5])
def test_residual_flow_needs_a_contraction(c: float) -> None:
    with pytest.raises(ValueError, match="lipschitz"):
        flows.ResidualFlow(2, lipschitz=c)


def test_residual_branch_is_a_contraction_after_training_steps() -> None:
    f = flows.ResidualFlow(2, hidden=[16], lipschitz=0.5, rng=0)
    for p in f.parameters():
        p.data[...] *= 20.0
    x, y = np.random.default_rng(0).normal(size=(2, 500, 2))
    gx, gy = f.g(nn.Tensor(x)).data, f.g(nn.Tensor(y)).data
    ratio = np.linalg.norm(gx - gy, axis=1) / np.linalg.norm(x - y, axis=1)
    assert ratio.max() <= 0.5**2 + 1e-12


def _params(n: int, m: int, K: int, seed: int) -> nn.Tensor:
    return nn.Tensor(np.random.default_rng(seed).normal(size=(n, m, 3 * K - 1)) * 2)


def test_spline_is_monotone_onto_the_interval() -> None:
    x = np.linspace(-3, 3, 2001)[:, None]
    p = nn.Tensor(np.broadcast_to(_params(1, 1, 6, 0).data, (2001, 1, 17)).copy())
    y, ld = flows.rq_spline(nn.Tensor(x), p)
    assert np.all(np.diff(y.data[:, 0]) > 0)
    assert abs(y.data[0, 0] + 3) < 1e-12 and abs(y.data[-1, 0] - 3) < 1e-12
    h = 1e-6
    up = flows.rq_spline(nn.Tensor(x + h), p)[0].data
    down = flows.rq_spline(nn.Tensor(x - h), p)[0].data
    slope = (up - down)[1:-1, 0] / (2 * h)
    assert np.allclose(np.log(slope), ld.data[1:-1], atol=1e-6)


def test_spline_is_the_identity_outside_with_unit_boundary_slope() -> None:
    x = nn.Tensor(np.array([[-5.0, 3.5], [3.0 - 1e-10, -3.0 + 1e-10]]))
    y, ld = flows.rq_spline(x, _params(2, 2, 4, 1))
    assert np.allclose(y.data[0], x.data[0]) and ld.data[0] == 0.0
    assert np.allclose(y.data[1], x.data[1], atol=1e-6)  # continuous at the boundary
    assert abs(ld.data[1]) < 1e-5  # derivative 1 there


def test_spline_inverse_and_its_parameter_gradients() -> None:
    x = nn.Tensor(np.random.default_rng(2).uniform(-2.9, 2.9, size=(6, 2)))
    p = _params(6, 2, 5, 3)
    p.requires_grad = True
    y, ld = flows.rq_spline(x, p, inverse=False)
    back, ld_inv = flows.rq_spline(y, p, inverse=True)
    assert np.allclose(back.data, x.data, atol=1e-10)
    assert np.allclose(ld.data, -ld_inv.data, atol=1e-8)
    assert nn.gradcheck(lambda q: flows.rq_spline(x, q)[1], [p]).passed
    assert nn.gradcheck(lambda q: flows.rq_spline(y, q, inverse=True)[0].sum(axis=1), [p]).passed


def test_spline_coupling_uses_bins_and_bound() -> None:
    f = flows.RQSplineCoupling(2, hidden=[4], bins=5, bound=2.0)
    assert f.outputs_per_dim == 14 and f.bound == 2.0
    out = f.forward(np.array([[0.0, 7.0]])).data
    assert np.allclose(out, [[0.0, 7.0]])
