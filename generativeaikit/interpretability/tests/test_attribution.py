"""Tests for gradient and perturbation attributions."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    deconvnet,
    input_gradient,
    integrated_gradients,
    occlusion,
    saliency,
)


@pytest.fixture
def mlp() -> nn.MLP:
    return nn.MLP([6, 5, 4, 3], activation="relu", rng=0)


def test_input_gradient_finite_differences(mlp: nn.MLP) -> None:
    x = np.random.default_rng(0).normal(size=(2, 6))
    g = input_gradient(mlp, x, np.array([0, 2]))
    eps = 1e-6
    for row, t in ((0, 0), (1, 2)):
        for i in range(6):
            d = np.zeros(6)
            d[i] = eps
            up = mlp(nn.Tensor((x[row] + d)[None]))
            dn = mlp(nn.Tensor((x[row] - d)[None]))
            fd = (up.data[0, t] - dn.data[0, t]) / (2 * eps)
            assert abs(g[row, i] - fd) < 1e-6


def test_saliency_linear() -> None:
    lin = nn.Linear(6, 2, rng=1)
    s = saliency(lin, np.ones((1, 6)), 1, channels=3)
    expected = np.abs(lin.weight.data[:, 1]).reshape(2, 3).max(axis=1)
    assert np.allclose(s[0], expected)


def test_occlusion_linear() -> None:
    lin = nn.Linear(4, 2, rng=2)
    x = np.array([[1.0, 2.0, -1.0, 0.5]])
    seg = np.array([0, 0, 1, 1])
    out = occlusion(lin, x, 0, seg)
    w = lin.weight.data[:, 0] * x[0]
    assert np.allclose(out[0], [w[:2].sum(), w[2:].sum()])


def test_integrated_gradients_linear_exact() -> None:
    lin = nn.Linear(3, 2, rng=3)
    x, base = np.array([[1.0, -2.0, 3.0]]), np.array([0.5, 0.5, 0.5])
    a = integrated_gradients(lin, x, 1, baseline=base, steps=4)
    assert np.allclose(a[0], lin.weight.data[:, 1] * (x[0] - base))


def test_integrated_gradients_completeness(mlp: nn.MLP) -> None:
    x = np.random.default_rng(1).normal(size=(1, 6))
    a = integrated_gradients(mlp, x, 1, steps=256)
    gap = mlp(nn.Tensor(x)).data[0, 1] - mlp(nn.Tensor(np.zeros((1, 6)))).data[0, 1]
    assert abs(a.sum() - gap) < 1e-3


def test_deconvnet_rules(mlp: nn.MLP) -> None:
    x = np.random.default_rng(2).normal(size=(3, 6))
    assert np.allclose(deconvnet(mlp, x, 1, "gradient"), input_gradient(mlp, x, 1))
    # manual backward with the modified ReLUs
    W = [layer.weight.data for layer in mlp.layers]
    b = [layer.bias.data for layer in mlp.layers]
    z1 = x @ W[0] + b[0]
    z2 = np.maximum(z1, 0) @ W[1] + b[1]
    g = np.zeros((3, 3))
    g[:, 1] = 1.0
    g2 = g @ W[2].T
    dec = np.maximum(np.maximum(g2, 0) @ W[1].T, 0) @ W[0].T
    gui = (np.maximum(np.maximum(g2, 0) * (z2 > 0) @ W[1].T, 0) * (z1 > 0)) @ W[0].T
    assert np.allclose(deconvnet(mlp, x, 1), dec)
    assert np.allclose(deconvnet(mlp, x, 1, "guided"), gui)


def test_deconvnet_errors() -> None:
    with pytest.raises(ValueError, match="ReLU"):
        deconvnet(nn.MLP([2, 3, 2], activation="tanh", rng=0), np.ones((1, 2)), 0)
    with pytest.raises(ValueError, match="rule"):
        deconvnet(nn.MLP([2, 3, 2], activation="relu", rng=0), np.ones((1, 2)), 0, "x")
    no_bias = nn.MLP([2, 3, 2], activation="relu", rng=0, bias=False)
    assert np.allclose(
        deconvnet(no_bias, np.ones((1, 2)), 0, "gradient"),
        input_gradient(no_bias, np.ones((1, 2)), 0),
    )
