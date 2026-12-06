"""Tests for ternary absmean quantization, the straight-through estimator and BitLinear."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def test_ternary_quantize_closed_form() -> None:
    W = np.random.default_rng(0).normal(size=(20, 10))
    t = ef.ternary_quantize(W)
    gamma = np.mean(np.abs(W))
    assert abs(float(t.scale) - gamma) < 1e-12
    assert set(np.unique(t.q)) <= {-1, 0, 1}
    assert np.array_equal(t.q, np.sign(W) * (np.abs(W) >= gamma / 2))
    assert np.allclose(t.dequantize(), t.q * gamma)
    assert np.all(ef.ternary_quantize(np.zeros(3)).q == 0)


def test_bitlinear_gradients_are_straight_through() -> None:
    layer = ef.BitLinear(6, 3, bias=True, rng=0)
    x = nn.Tensor(np.random.default_rng(1).normal(size=(4, 6)), requires_grad=True)
    g = np.random.default_rng(2).normal(size=(4, 3))
    y = layer(x)
    (y * nn.Tensor(g)).sum().backward()
    xq = ef.absmax_quantize(x.data, 8, axis=-1).dequantize()
    wq = layer.ternary().dequantize()
    assert np.allclose(y.data, xq @ wq + layer.bias.data)
    assert np.allclose(layer.weight.grad, xq.T @ g)
    assert np.allclose(x.grad, g @ wq.T)
    with pytest.raises(ValueError):
        ef.BitLinear(2, 2, bits=1)


def test_bitnet_swaps_layers_and_trains() -> None:
    mlp = nn.MLP([4, 16, 1], rng=0)
    m = ef.bitnet(mlp)
    assert np.allclose(m.layers[0].weight.data, mlp.layers[0].weight.data)
    assert m.layers[0].bias is not None
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 4))
    y = np.sin(x[:, :1]) + x[:, 1:2]
    res = nn.train(
        m,
        [None] * 150,
        lambda mm, _: ((mm(nn.Tensor(x)) - nn.Tensor(y)) ** 2).mean(),
        nn.Adam(m.parameters(), lr=0.01),
        150,
    )
    assert res.losses[-1] < 0.5 * res.losses[0]
    nobias = ef.BitLinear.from_linear(nn.Linear(2, 2, bias=False, rng=0))
    assert nobias.bias is None
    with pytest.raises(TypeError):
        ef.bitnet(nn.TinyGPT(8, 8, 1, 2, 4, seed=0), layers=["blocks.0.attn"])
