"""Tests for vector quantization and VQGAN training."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.adversarial import VQAutoencoder, nearest_codes, train_vqgan, vector_quantize


def test_nearest_codes_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    z, cb = rng.normal(size=(30, 3)), rng.normal(size=(7, 3))
    brute = [int(np.argmin([np.linalg.norm(r - c) for c in cb])) for r in z]
    assert nearest_codes(z, cb).tolist() == brute
    with pytest.raises(ValueError):
        nearest_codes(z, cb[:, :2])


def test_straight_through_and_vq_gradients() -> None:
    rng = np.random.default_rng(1)
    z_np, cb_np = rng.normal(size=(5, 2)), rng.normal(size=(3, 2))
    upstream = rng.normal(size=(5, 2))
    z, cb = nn.Tensor(z_np, True), nn.Tensor(cb_np, True)
    z_q, loss, idx = vector_quantize(z, cb, beta=0.25)
    assert np.allclose(z_q.data, cb_np[idx])
    (z_q * nn.Tensor(upstream)).sum().backward()
    assert np.allclose(z.grad, upstream)  # straight through
    assert cb.grad is None or np.allclose(cb.grad, 0)
    z.grad, cb.grad = None, None
    loss.backward()
    e = cb_np[idx]
    n = z_np.size
    assert np.allclose(z.grad, 0.25 * 2 * (z_np - e) / n)  # commitment pulls z
    expected = np.zeros_like(cb_np)
    np.add.at(expected, idx, 2 * (e - z_np) / n)  # codebook term pulls codes
    assert np.allclose(cb.grad, expected)
    assert abs(loss.item() - 1.25 * ((z_np - e) ** 2).mean()) < 1e-10
    with pytest.raises(ValueError):
        vector_quantize(z, cb, beta=0.0)


def test_autoencoder_shapes() -> None:
    ae = VQAutoencoder(channels=2, codes=5, dim=3, width=4, rng=0)
    out, loss, idx = ae(nn.Tensor(np.ones((2, 2, 8, 8))))
    assert out.shape == (2, 2, 8, 8) and idx.shape == (2, 4, 4)
    assert idx.max() < 5 and loss.item() >= 0


def _blocks() -> np.ndarray:
    rng = np.random.default_rng(0)
    x = np.zeros((32, 1, 8, 8))
    for i in range(32):
        r, c = rng.integers(0, 4, size=2) * 2
        x[i, 0, r : r + 4, c : c + 4] = 1.0
    return x


@pytest.mark.parametrize("weight", [0.0, 0.1])
def test_train_vqgan_learns(weight: float) -> None:
    r = train_vqgan(_blocks(), steps=60, codes=8, dim=2, adversarial_weight=weight, batch=8, seed=0)
    assert r.reconstruction[-10:].mean() < 0.6 * r.reconstruction[:5].mean()
    assert int(r.codebook_usage.sum()) == 16 * 16
    assert (r.codebook_usage > 0).sum() >= 2
    assert r.outputs.shape == (16, 1, 8, 8)


def test_train_vqgan_validation() -> None:
    with pytest.raises(ValueError):
        train_vqgan(np.zeros((4, 8, 8)), steps=1)
    with pytest.raises(ValueError, match="non-negative"):
        train_vqgan(np.zeros((4, 1, 4, 4)), steps=1, adversarial_weight=-1.0)
    with pytest.raises(ValueError):
        train_vqgan(np.zeros((4, 1, 4, 4)), steps=0)
