"""Every flow: inverse round trip and log_det against a brute-force Jacobian determinant."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from generativeaikit import flows
from generativeaikit import neural as nn


def _perturb(f: flows.Flow, seed: int = 0, std: float = 0.3) -> flows.Flow:
    """Move every parameter off its initialization, so identity-like inits do not hide bugs."""
    gen = np.random.default_rng(seed)
    for p in f.parameters():
        p.data[...] += gen.normal(0.0, std, size=p.data.shape)
    return f


def _actnorm() -> flows.Flow:
    f = flows.ActNorm(2)
    f.initialize(np.random.default_rng(3).normal(1.0, 2.0, size=(50, 2)))
    return f


FACTORIES: dict[str, Callable[[], flows.Flow]] = {
    "additive": lambda: _perturb(flows.AdditiveCoupling(2, hidden=[8], rng=0)),
    "additive3": lambda: _perturb(flows.AdditiveCoupling(3, hidden=[8], parity=1, rng=0)),
    "affine": lambda: _perturb(flows.AffineCoupling(2, hidden=[8], rng=0)),
    "affine3": lambda: _perturb(flows.AffineCoupling(3, hidden=[8], parity=1, rng=0)),
    "scaling": lambda: _perturb(flows.Scaling(3)),
    "permute": lambda: flows.Permute([2, 0, 1]),
    "maf": lambda: _perturb(flows.MAF(3, hidden=[8], rng=0)),
    "iaf": lambda: _perturb(flows.IAF(3, hidden=[8], rng=0)),
    "actnorm": _actnorm,
    "invlinear": lambda: _perturb(flows.InvertibleLinear(3, rng=0)),
    "planar": lambda: _perturb(flows.PlanarFlow(2, rng=0), std=1.0),
    "residual": lambda: _perturb(flows.ResidualFlow(2, hidden=[8], terms=40, rng=0)),
    "spline": lambda: _perturb(flows.RQSplineCoupling(2, hidden=[8], bins=5, rng=0)),
    "spline3": lambda: _perturb(flows.RQSplineCoupling(3, hidden=[8], bins=4, parity=1, rng=0)),
    "cnf": lambda: _perturb(flows.CNF(2, hidden=[8], steps=30, rng=0)),
    "gaussianization": lambda: flows.MarginalGaussianization(
        np.random.default_rng(0).exponential(size=(100, 2))
    ),
    "sequence": lambda: flows.FlowSequence(
        [_perturb(f, i) for i, f in enumerate(flows.glow_stack(2, 2, hidden=[8], seed=0))]
    ),
}


def _points(f: flows.Flow) -> np.ndarray:
    x = np.random.default_rng(7).normal(size=(5, f.dim)) * 1.5
    if isinstance(f, flows.MarginalGaussianization):
        x = np.abs(x) + 0.1  # inside the support of the fitted exponential sample
    return x


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_round_trips(name: str) -> None:
    f = FACTORIES[name]()
    x = _points(f)
    with nn.no_grad():
        assert np.allclose(f.inverse(f.forward(x)).data, x, atol=1e-7)
        z = f.forward(x).data
        assert np.allclose(f.forward(f.inverse(z)).data, z, atol=1e-7)


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_log_det_matches_brute_force(name: str) -> None:
    f = FACTORIES[name]()
    x = _points(f)
    with nn.no_grad():
        brute = flows.brute_force_log_det(lambda a: f.forward(a).data, x)
        assert np.allclose(f.log_det(x).data, brute, atol=1e-5)
        # the inverse's log-determinant is minus the forward one at the preimage
        z = f.forward(x).data
        _, ld_inv = f.inverse_and_log_det(nn.Tensor(z))
        assert np.allclose(ld_inv.data, -f.log_det(x).data, atol=1e-6)


@pytest.mark.parametrize("name", ["affine", "maf", "spline", "residual", "invlinear"])
def test_log_prob_gradients_match_finite_differences(name: str) -> None:
    f = FACTORIES[name]()
    x = nn.Tensor(_points(f), requires_grad=True)
    result = nn.gradcheck(lambda a: flows.log_prob(f, a), [x])
    assert result.passed, result.max_abs_error


@pytest.mark.parametrize("name", ["planar", "iaf", "cnf"])
def test_sampling_direction_gradients_match_finite_differences(name: str) -> None:
    f = FACTORIES[name]()
    z = nn.Tensor(_points(f), requires_grad=True)

    def fn(a: nn.Tensor) -> nn.Tensor:
        x, ld = f.inverse_and_log_det(a)
        return x.sum(axis=1) + ld

    assert nn.gradcheck(fn, [z]).passed


def test_log_prob_integrates_to_one() -> None:
    f = FACTORIES["affine"]()
    with nn.no_grad():
        log_z = flows.grid_log_partition(lambda a: -flows.log_prob(f, a).data, lim=12.0, n=400)
    assert abs(log_z) < 1e-3
