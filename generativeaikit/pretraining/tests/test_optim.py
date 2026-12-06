import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt


def test_cubic_newton_schulz_converges_to_the_polar_factor() -> None:
    G = np.random.default_rng(0).normal(size=(4, 6))
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    X = pt.newton_schulz(G, steps=40, coefficients=(1.5, -0.5, 0.0))
    assert np.allclose(X, U @ Vt, atol=1e-8)
    assert np.allclose(pt.newton_schulz(G.T, 40, (1.5, -0.5, 0.0)), (U @ Vt).T, atol=1e-8)


def test_quintic_newton_schulz_flattens_singular_values() -> None:
    G = np.random.default_rng(1).normal(size=(8, 5))
    s = np.linalg.svd(pt.newton_schulz(G), compute_uv=False)
    assert s.min() > 0.6 and s.max() < 1.25
    with pytest.raises(ValueError, match="coefficients"):
        pt.newton_schulz(G, coefficients=(1.0, 2.0))


def test_muon_step() -> None:
    for nesterov in (True, False):
        p = nn.Tensor(np.zeros((6, 3)), requires_grad=True)
        p.grad = np.random.default_rng(0).normal(size=(6, 3))
        opt = pt.Muon([p], lr=0.1, momentum=0.5, nesterov=nesterov, ns_steps=3)
        g = p.grad.copy()
        opt.step()
        d = g + 0.5 * g if nesterov else g
        assert np.allclose(p.data, -0.1 * np.sqrt(2) * pt.newton_schulz(d, 3))
    with pytest.raises(ValueError, match="matrices"):
        pt.Muon([nn.Tensor(np.zeros(3), requires_grad=True)])


def test_scaled_adam_and_group_errors() -> None:
    p = nn.Tensor(np.ones(2), requires_grad=True)
    with pytest.raises(ValueError, match="scales"):
        pt.ScaledAdam([p], [1.0, 2.0])
    with pytest.raises(ValueError, match="one ratio"):
        pt.OptimizerGroup([], [])


def test_optimizer_group_steps_every_member() -> None:
    a, b = (nn.Tensor(np.ones(1), requires_grad=True) for _ in range(2))
    a.grad, b.grad = np.ones(1), np.ones(1)
    g = pt.OptimizerGroup([nn.SGD([a], lr=0.2), nn.SGD([b], lr=0.1)], [1.0, 0.5])
    assert g.lr == 0.2
    g.step()
    assert np.allclose([a.data[0], b.data[0]], [0.8, 0.9]) and g.t == 1


def test_muon_param_groups_cover_every_parameter() -> None:
    m = pt.TinyTransformer(5, 8, 2, 2, 4, seed=0)
    hidden, other = pt.muon_param_groups(m)
    assert len(hidden) + len(other) == len(m.parameters())
    assert all(p.ndim == 2 for p in hidden)
    assert m.tok.weight in other and m.heads[0].weight in other
