"""TanhMLP: closed-form Jacobians, JVPs, traces, Lipschitz bounds and time inputs."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import flows
from generativeaikit import neural as nn


def test_needs_two_sizes() -> None:
    with pytest.raises(ValueError, match="at least"):
        flows.TanhMLP([2])


@pytest.mark.parametrize("time", [False, True])
def test_jacobian_jvp_and_trace_match_finite_differences(time: bool) -> None:
    f = flows.TanhMLP([3, 8, 8, 3], time=time, rng=0)
    x = np.random.default_rng(0).normal(size=(4, 3))
    t = 0.3 if time else None
    J = f.jacobian(nn.Tensor(x), t).data
    brute = flows.brute_force_jacobian(lambda a: f(nn.Tensor(a), t).data, x)
    assert np.allclose(J, brute, atol=1e-8)
    v = np.random.default_rng(1).normal(size=(4, 3))
    assert np.allclose(f.jvp(nn.Tensor(x), nn.Tensor(v), t).data, np.einsum("nij,nj->ni", J, v))
    assert np.allclose(f.trace(nn.Tensor(x), t).data, np.trace(J, axis1=1, axis2=2))


def test_jacobian_is_differentiable_in_the_parameters() -> None:
    f = flows.TanhMLP([2, 4, 2], rng=0)
    W = f.layers[0].weight
    x = nn.Tensor(np.random.default_rng(0).normal(size=(3, 2)))

    def fn(w: nn.Tensor) -> nn.Tensor:
        f.layers[0].weight = w
        return f.trace(x)

    assert nn.gradcheck(fn, [W]).passed


def test_time_accepts_a_scalar_or_one_value_per_row() -> None:
    f = flows.TanhMLP([2, 8, 2], time=True, rng=0)
    x = nn.Tensor(np.random.default_rng(0).normal(size=(3, 2)))
    rows = f(x, [0.1, 0.5, 0.9]).data
    for i, t in enumerate([0.1, 0.5, 0.9]):
        assert np.allclose(rows[i], f(x, t).data[i])
    assert np.allclose(f(x).data, f(x, 0.0).data)
    assert not np.allclose(f(x, 0.0).data, f(x, 1.0).data)


def test_lipschitz_bound_caps_every_spectral_norm() -> None:
    f = flows.TanhMLP([2, 16, 2], lipschitz=0.7, rng=0)
    for p in f.parameters():
        p.data[...] *= 10.0
    assert all(np.linalg.norm(W.data, 2) <= 0.7 + 1e-12 for W in f.weights())
    x = np.random.default_rng(0).normal(size=(200, 2))
    J = f.jacobian(nn.Tensor(x)).data
    assert np.linalg.norm(J, ord=2, axis=(1, 2)).max() <= 0.7**2 + 1e-12


def test_scale_zero_gives_a_constant_map() -> None:
    f = flows.TanhMLP([2, 4, 2], scale=0.0, rng=0)
    out = f(nn.Tensor(np.random.default_rng(0).normal(size=(5, 2)))).data
    assert np.allclose(out, out[0])
