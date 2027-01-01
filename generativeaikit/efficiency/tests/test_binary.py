"""Tests for binarized layers and the packed-bit product."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def test_binarize_passes_the_gradient_only_inside_the_unit_interval() -> None:
    x = nn.Tensor(np.array([-2.0, -1.0, 0.0, 0.5, 1.5]), requires_grad=True)
    y = ef.binarize(x)
    (y * nn.Tensor(np.arange(1.0, 6.0))).sum().backward()
    assert np.array_equal(y.data, [-1, -1, 1, 1, 1])
    assert np.allclose(x.grad, [0, 2, 3, 4, 0])


def test_binary_linear_clips_latent_weights_and_uses_signs() -> None:
    layer = ef.BinaryLinear(4, 3, rng=0)
    layer.weight.data *= 5
    x = np.random.default_rng(1).normal(size=(6, 4))
    out = layer(nn.Tensor(x)).data
    assert np.abs(layer.weight.data).max() <= 1
    sign = np.where(layer.weight.data >= 0, 1, -1)
    assert np.allclose(out, np.where(x >= 0, 1, -1) @ sign / 2)
    real = ef.BinaryLinear(4, 3, binary_input=False, rng=0)
    assert np.allclose(real(nn.Tensor(x)).data, x @ np.where(real.weight.data >= 0, 1, -1) / 2)


def test_binary_mlp_learns_and_validates() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(256, 2))
    labels = (x[:, 0] > x[:, 1]).astype(int)
    model = ef.BinaryMLP([2, 32, 2], rng=0)
    opt = nn.Adam(model.parameters(), lr=1e-2)
    for _ in range(100):
        opt.zero_grad()
        nn.cross_entropy(model(nn.Tensor(x)), labels).backward()
        opt.step()
    assert np.mean(model(nn.Tensor(x)).data.argmax(axis=1) == labels) > 0.9
    with pytest.raises(ValueError):
        ef.BinaryMLP([3])


@pytest.mark.parametrize("n", [1, 7, 8, 19])
def test_xnor_matmul_equals_the_product(n: int) -> None:
    rng = np.random.default_rng(n)
    A, B = rng.choice([-1, 1], size=(5, n)), rng.choice([-1, 1], size=(n, 4))
    assert np.array_equal(ef.xnor_matmul(A, B), A @ B)
    with pytest.raises(ValueError):
        ef.xnor_matmul(A, B[:-1] if n > 1 else np.ones((2, 4)))
    with pytest.raises(ValueError):
        ef.xnor_matmul(0 * A, B)
