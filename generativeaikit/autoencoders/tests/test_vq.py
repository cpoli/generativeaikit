"""VQ-VAE: nearest-code search, the straight-through estimator, the VQ losses and usage."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.autoencoders.systems.vq import (
    VQVAE,
    HierarchicalVQVAE,
    VectorQuantizer,
    codebook_perplexity,
    straight_through,
    train_vqvae,
)
from generativeaikit.datasets import digits

_X = digits(256, seed=0).images.reshape(256, -1).astype(np.float64)


def test_nearest_matches_brute_force() -> None:
    vq = VectorQuantizer(7, 3, rng=1)
    z = np.random.default_rng(2).standard_normal((40, 3))
    e = vq.codebook.weight.data
    brute = np.array([np.argmin([np.sum((r - c) ** 2) for c in e]) for r in z])
    assert np.array_equal(vq.nearest(z), brute)


def test_straight_through_has_identity_jacobian() -> None:
    rng = np.random.default_rng(0)
    z_e = nn.Tensor(rng.standard_normal((5, 3)), requires_grad=True)
    target = nn.Tensor(np.round(z_e.data))
    upstream = rng.standard_normal((5, 3))
    out = straight_through(z_e, target)
    (out * upstream).sum().backward()
    assert np.array_equal(out.data, target.data)
    assert z_e.grad is not None and np.allclose(z_e.grad, upstream)


def test_vq_loss_values_and_gradients() -> None:
    vq = VectorQuantizer(4, 2, beta=0.25, rng=0)
    rng = np.random.default_rng(1)
    z_e = nn.Tensor(rng.standard_normal((6, 2)), requires_grad=True)
    z_q, codes, loss = vq(z_e)
    e = vq.codebook.weight.data[codes]
    d2 = ((z_e.data - e) ** 2).sum(axis=1)
    assert abs(loss.item() - 1.25 * d2.mean()) < 1e-10
    assert np.allclose(z_q.data, e)
    loss.backward()
    # The codebook term pulls e towards sg(z_e); the commitment term pushes z_e towards sg(e).
    assert z_e.grad is not None and np.allclose(z_e.grad, 0.25 * 2 * (z_e.data - e) / 6)
    grad = vq.codebook.weight.grad
    assert grad is not None
    expected = np.zeros_like(grad)
    np.add.at(expected, codes, 2 * (e - z_e.data) / 6)
    assert np.allclose(grad, expected)


def test_perplexity_bounds() -> None:
    assert abs(codebook_perplexity(np.arange(8), 8) - 8.0) < 1e-10
    assert abs(codebook_perplexity(np.full(9, 3), 8) - 1.0) < 1e-10
    mixed = codebook_perplexity(np.array([0, 0, 0, 1]), 4)
    assert 1.0 < mixed < 2.0


def test_vqvae_learns_and_uses_its_codebook() -> None:
    model = VQVAE(64, n_latents=4, codebook_size=16, rng=0)
    assert model.num_parameters() < 25_000
    r = train_vqvae(model, _X, 400, lr=3e-3)
    baseline = ((_X - _X.mean(axis=0)) ** 2).sum(axis=1).mean()
    error = ((model.reconstruct(_X) - _X) ** 2).sum(axis=1).mean()
    assert error < 0.5 * baseline
    assert r.usage.shape == (1, 16) and int(r.usage.sum()) == 256 * 4
    assert np.all(r.perplexity >= 1.0) and np.all(r.perplexity <= 16.0)
    assert r.reconstruction[-20:].mean() < r.reconstruction[:20].mean()


def test_hierarchical_vqvae_codes_and_top_only_decoding() -> None:
    model = HierarchicalVQVAE(64, n_top=1, n_bottom=4, codebook_size=8, rng=0)
    r = train_vqvae(model, _X, 300, lr=3e-3)
    assert r.usage.shape == (2, 8) and r.usage[0].sum() == 256 and r.usage[1].sum() == 1024
    codes = model.encode(_X[:10])
    assert codes.shape == (10, 5) and model.code_shape == (5, 8)
    assert np.allclose(model.decode(codes), model.reconstruct(_X[:10]))
    full = ((model.reconstruct(_X) - _X) ** 2).sum(axis=1).mean()
    top_only = model.decode_top_only(model.encode(_X)[:, :1])
    assert full < ((top_only - _X) ** 2).sum(axis=1).mean()


def test_validation() -> None:
    with pytest.raises(ValueError, match="codes"):
        VQVAE(16, n_latents=2, rng=0).decode(np.zeros((2, 3), dtype=np.int64))
    with pytest.raises(ValueError, match="x"):
        VQVAE(16, rng=0).encode(np.zeros((2, 15)))
    with pytest.raises(ValueError, match="top_codes"):
        HierarchicalVQVAE(16, rng=0).decode_top_only(np.zeros((2, 2), dtype=np.int64))
