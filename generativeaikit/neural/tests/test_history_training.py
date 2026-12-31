"""Nesterov, AdaGrad, RMSProp and the neural tangent kernel (neural history modules)."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import (
    AdaGrad,
    Nesterov,
    NTKNet,
    RMSProp,
    empirical_ntk,
    relu_ntk,
)


def parameter(*values):
    return nn.Tensor(np.array(values, dtype=float), requires_grad=True)


def constant_gradient_path(opt, p, g, steps):
    path = [p.data.copy()]
    for _ in range(steps):
        p.grad = np.array(g, dtype=float)
        opt.step()
        path.append(p.data.copy())
    return np.array(path)


def test_nesterov_is_the_look_ahead_form():
    curvature, lr, mu = np.array([1.0, 10.0]), 0.05, 0.8
    p = parameter(1.0, -2.0)
    opt = Nesterov([p], lr=lr, momentum=mu)
    x, v = p.data.copy(), np.zeros(2)
    for _ in range(20):
        p.grad = curvature * p.data
        opt.step()
        v = mu * v + curvature * (x - lr * mu * v)  # the gradient taken ahead
        x = x - lr * v
        assert np.allclose(p.data, x - lr * mu * v, rtol=1e-6)


def test_nesterov_without_momentum_is_sgd():
    a, b = parameter(1.0), parameter(1.0)
    path = constant_gradient_path(Nesterov([a], lr=0.1, momentum=0.0), a, [2.0], 5)
    assert np.allclose(path, constant_gradient_path(nn.SGD([b], lr=0.1), b, [2.0], 5), rtol=1e-6)


def test_adagrad_step_falls_as_one_over_root_t():
    p = parameter(0.0, 0.0)
    path = constant_gradient_path(AdaGrad([p], lr=0.1), p, [3.0, 0.01], 50)
    steps = -np.diff(path, axis=0)
    expected = 0.1 / np.sqrt(np.arange(1, 51))
    assert np.allclose(steps, expected[:, None], rtol=1e-6)


def test_rmsprop_step_settles_at_the_learning_rate():
    p, rho = parameter(0.0), 0.9
    path = constant_gradient_path(RMSProp([p], lr=0.1, rho=rho), p, [3.0], 200)
    steps = -np.diff(path[:, 0])
    assert np.allclose(steps, 0.1 / np.sqrt(1 - rho ** np.arange(1, 201)), rtol=1e-6)
    assert np.isclose(steps[-1], 0.1, rtol=1e-6)


@pytest.mark.parametrize(
    ("make", "name"),
    [
        (lambda p: Nesterov(p, momentum=1.5), "momentum"),
        (lambda p: AdaGrad(p, eps=0.0), "eps"),
        (lambda p: RMSProp(p, rho=-0.1), "rho"),
        (lambda p: RMSProp(p, eps=0.0), "eps"),
    ],
)
def test_optimizer_validation(make, name):
    with pytest.raises(ValueError, match=name):
        make([parameter(1.0)])


def test_empirical_ntk_matches_the_closed_form_gradients():
    x = np.random.default_rng(0).normal(size=(6, 3))
    model = NTKNet(3, 32, seed=1)
    w, a = model.hidden.data, model.readout.data
    h = x @ w
    readout = np.maximum(h, 0) @ np.maximum(h, 0).T
    active = (h > 0) * a[:, 0]
    expected = (readout + (active @ active.T) * (x @ x.T)) / 32
    assert np.allclose(empirical_ntk(model, x), expected, rtol=1e-6)
    assert all(p.grad is None for p in model.parameters())


def test_ntk_approaches_its_limit_with_width():
    x = np.random.default_rng(0).normal(size=(8, 4))
    limit = relu_ntk(x, x)
    errors = [
        np.mean([np.linalg.norm(empirical_ntk(NTKNet(4, m, s), x) - limit) for s in range(5)])
        for m in (64, 4096)
    ]
    assert errors[1] < errors[0] / 4  # 1 / sqrt(64) predicts a factor 8
    assert errors[1] < 0.1 * np.linalg.norm(limit)


def test_empirical_ntk_ignores_unused_parameters_and_wants_scalars():
    model = NTKNet(2, 4, seed=0)
    expected = empirical_ntk(model, np.eye(2))
    model.unused = parameter(1.0)
    assert np.allclose(empirical_ntk(model, np.eye(2)), expected, rtol=1e-6)
    with pytest.raises(ValueError, match="one output"):
        empirical_ntk(nn.Linear(2, 3), np.eye(2))


def test_relu_ntk_rejects_zero_inputs():
    with pytest.raises(ValueError, match="nonzero"):
        relu_ntk(np.zeros((1, 2)), np.eye(2))
