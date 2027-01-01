"""GAE, the natural gradient and the trust-region step against exact solutions."""

import numpy as np
import pytest

from generativeaikit.alignment import (
    conjugate_gradient,
    gae,
    policy_kl,
    softmax_fisher,
    trust_region_step,
)


def test_gae_matches_the_definition():
    rng = np.random.default_rng(0)
    r, v, gamma, lam = rng.normal(size=(2, 5)), rng.normal(size=(2, 6)), 0.9, 0.7
    delta = r + gamma * v[:, 1:] - v[:, :-1]
    want = [sum((gamma * lam) ** k * delta[:, t + k] for k in range(5 - t)) for t in range(5)]
    assert np.allclose(gae(r, v, gamma, lam), np.transpose(want), rtol=1e-6)


@pytest.mark.parametrize(
    "args",
    [([1.0], [1.0, 0.0]), ([[1.0]], [[1.0]]), ([[1.0]], [[1.0, 0.0]], 1.1)],
)
def test_gae_failures(args):
    with pytest.raises(ValueError):
        gae(*args)
    with pytest.raises(ValueError, match="lam"):
        gae([[1.0]], [[1.0, 0.0]], lam=-0.1)


def test_conjugate_gradient_solves_a_linear_system():
    m = np.random.default_rng(1).normal(size=(6, 6))
    A, b = m @ m.T + np.eye(6), np.arange(6.0)
    got = conjugate_gradient(lambda v: A @ v, b, iterations=20, tol=1e-24)
    assert np.allclose(got, np.linalg.solve(A, b), rtol=1e-6)


def test_conjugate_gradient_stops_at_the_iteration_limit():
    A, b = np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([1.0, 2.0])
    got = conjugate_gradient(lambda v: A @ v, b, iterations=1)
    assert np.allclose(got, b * (b @ b) / (b @ A @ b), rtol=1e-6)  # one steepest-descent step


def test_fisher_is_the_curvature_of_the_kl():
    rng = np.random.default_rng(2)
    z, w, v = rng.normal(size=(3, 4)), np.array([0.5, 0.3, 0.2]), rng.normal(size=(3, 4))
    curvature = float((v * softmax_fisher(z, w, damping=0.0)(v)).sum())
    eps = 1e-3
    kl = policy_kl(z, z + eps * v, w) + policy_kl(z, z - eps * v, w)
    assert np.isclose(kl / eps**2, curvature, rtol=1e-4)  # a finite difference


def test_trust_region_step_uses_the_region_and_stays_inside():
    gain, w = np.array([[1.0, 0.0, 0.5]]), np.array([1.0])

    def value(z):
        p = np.exp(z) / np.exp(z).sum()
        return float((p * gain).sum())

    z, pi = np.zeros((1, 3)), np.full((1, 3), 1 / 3)
    grad = pi * (gain - value(z))
    for delta in (1e-4, 1e-2):
        new = trust_region_step(z, grad, w, value, delta=delta)
        assert delta / 8 < policy_kl(z, new, w) <= delta
        assert value(new) > value(z)


def test_trust_region_step_refuses_useless_steps():
    z, w = np.zeros((1, 2)), np.array([1.0])
    grad = np.array([[0.25, -0.25]])
    assert np.array_equal(trust_region_step(z, 0 * grad, w, lambda _: 0.0), z)
    assert np.array_equal(trust_region_step(z, grad, w, lambda _: 0.0), z)  # never improves
    with pytest.raises(ValueError, match="delta"):
        trust_region_step(z, grad, w, lambda _: 0.0, delta=0.0)
