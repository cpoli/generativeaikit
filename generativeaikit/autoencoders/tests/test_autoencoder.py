"""Autoencoders: linear = PCA, Kramer's nonlinear PCA, and the denoising closed forms."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.autoencoders.systems.autoencoder import (
    Autoencoder,
    corrupt,
    denoising_score,
    optimal_linear_denoiser,
    train_autoencoder,
)
from generativeaikit.autoencoders.utils.linalg import pca, principal_angles
from generativeaikit.datasets import gaussian_mixture


def _anisotropic(n: int = 400, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rotation = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    return rng.standard_normal((n, 6)) * np.array([3, 2, 1, 0.5, 0.3, 0.1]) @ rotation + 1.0


def test_linear_autoencoder_spans_the_svd_subspace() -> None:
    x = _anisotropic()
    ae = Autoencoder((6, 2), rng=0)
    r = train_autoencoder(ae, x, 2000, lr=0.02, batch_size=64)
    components, _, _ = pca(x, 2)
    # Independent oracle: the top right singular vectors of the centred data.
    _, _, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    assert principal_angles(components, vt[:2].T).max() < 1e-6  # arccos near 1: ~sqrt(eps)
    assert principal_angles(ae.decoder.layers[0].weight.data.T, vt[:2].T).max() < 0.05
    # Eckart-Young: the best rank-2 error is the sum of the discarded eigenvalues.
    discarded = np.linalg.eigvalsh(np.cov(x.T, bias=True))[:4].sum()
    assert discarded <= r.final_loss < discarded * 1.02


def test_kramer_bottleneck_beats_linear_pca_on_an_arc() -> None:
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, np.pi, 300)
    arc = np.c_[np.cos(theta), np.sin(theta)] + 0.03 * rng.standard_normal((300, 2))
    nonlinear = train_autoencoder(Autoencoder((2, 16, 1), rng=0), arc, 1500, lr=0.02,
                                  batch_size=64)  # fmt: skip
    linear = train_autoencoder(Autoencoder((2, 1), rng=0), arc, 1000, lr=0.02, batch_size=64)
    # Failure case: one linear component leaves the arc's other direction unexplained.
    _, _, var = pca(arc, 2)
    assert abs(linear.final_loss - var[1]) < 0.01
    assert nonlinear.final_loss < 0.05 * linear.final_loss


def test_linear_denoiser_matches_the_wiener_filter() -> None:
    y = np.random.default_rng(1).standard_normal((2000, 3)) * np.array([2.0, 1.0, 0.5])
    ae = Autoencoder((3, 3), rng=0)
    train_autoencoder(ae, y, 1000, lr=0.01, batch_size=256, noise=1.0)
    learned = ae.encoder.layers[0].weight.data @ ae.decoder.layers[0].weight.data
    expect = optimal_linear_denoiser(np.cov(y.T, bias=True), 1.0)
    assert np.abs(learned - expect).max() < 0.05
    # Closed form along each axis: s^2 / (s^2 + sigma^2).
    assert np.allclose(optimal_linear_denoiser(np.diag([4.0, 1.0, 0.25]), 1.0),
                       np.diag([0.8, 0.5, 0.2]))  # fmt: skip


def test_denoising_score_points_along_the_smoothed_density() -> None:
    sigma = 0.3
    data = gaussian_mixture(2000, seed=0)
    # Tweedie: the optimal denoiser gives the score of the data convolved with the noise,
    # which for this mixture is the same mixture with a wider component scale.
    smoothed = gaussian_mixture(1, scale=float(np.sqrt(0.2**2 + sigma**2))).log_density
    assert smoothed is not None
    ae = Autoencoder((2, 64, 64), activation="relu", rng=0)
    train_autoencoder(ae, data.x, 1000, lr=3e-3, batch_size=128, noise=sigma)
    points = data.x[:200]
    score = denoising_score(ae, points, sigma)
    eps = 1e-5
    fd = np.stack([(smoothed(points + eps * e) - smoothed(points - eps * e)) / (2 * eps)
                   for e in np.eye(2)], axis=1)  # fmt: skip
    cosine = (score * fd).sum(1) / np.linalg.norm(score, axis=1) / np.linalg.norm(fd, axis=1)
    assert np.median(cosine) > 0.9


def test_bernoulli_output_and_masking_noise() -> None:
    x = (np.random.default_rng(0).random((64, 8)) < 0.5) * 1.0
    ae = Autoencoder((8, 8), output="bernoulli", rng=0)
    r = train_autoencoder(ae, x, 300, lr=0.05, noise=0.2, corruption="masking")
    assert r.final_loss < r.losses[0]
    out = ae.reconstruct(x)
    assert ((out > 0) & (out < 1)).all()
    masked = corrupt(np.ones((4, 5)), 1.0, kind="masking")
    assert not masked.any()
    assert np.array_equal(corrupt(x, 0.0), x)


def test_validation() -> None:
    with pytest.raises(ValueError, match="output"):
        Autoencoder((2, 1), output="poisson")
    with pytest.raises(ValueError, match="kind"):
        corrupt(np.zeros((1, 1)), 0.1, kind="salt")
    with pytest.raises(ValueError, match="nonnegative"):
        corrupt(np.zeros((1, 1)), -0.1)
    ae = Autoencoder((2, 1))
    with pytest.raises(ValueError, match="noise"):
        train_autoencoder(ae, np.zeros((2, 2)), 1, noise=-1.0)
    with pytest.raises(ValueError, match="corruption"):
        train_autoencoder(ae, np.zeros((2, 2)), 1, corruption="salt")
