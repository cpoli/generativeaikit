"""VAEs: the ELBO and IWAE bounds against exact and quadrature log-likelihoods."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.autoencoders.systems.vae import (
    VAE,
    active_units,
    elbo,
    iwae_bound,
    kl_annealing,
    reparameterize,
    train_vae,
)
from generativeaikit.autoencoders.utils.linalg import linear_gaussian_log_likelihood
from generativeaikit.autoencoders.utils.losses import gaussian_kl


def _linear_data(n: int = 256, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((4, 2))
    return rng.standard_normal((n, 2)) @ w.T + 0.3 * rng.standard_normal((n, 4)) + 0.5


def _decoder_params(model: VAE) -> tuple[np.ndarray, np.ndarray]:
    layer = model.decoder.layers[0]
    return layer.weight.data.T, layer.bias.data


def test_linear_gaussian_vae_bounds_sandwich_the_exact_likelihood() -> None:
    x = _linear_data()
    model = VAE(4, 2, likelihood="gaussian", noise_var=0.09, rng=0)
    r = train_vae(model, x, 1500, lr=0.02, batch_size=64)
    assert r.losses[-100:].mean() < r.losses[:100].mean()
    exact = linear_gaussian_log_likelihood(x, *_decoder_params(model), 0.09).mean()
    bound = elbo(model, x, n_samples=200).mean()
    iw = [iwae_bound(model, x, k=k).mean() for k in (1, 10, 200)]
    # Jensen: ELBO <= IWAE_k <= log p, IWAE increasing in k and tight at large k.
    assert abs(iw[0] - bound) < 0.05
    assert bound < iw[1] < iw[2] <= exact + 1e-3
    assert exact - iw[2] < 0.02
    # The linear-Gaussian posterior is Gaussian: the trained ELBO is nearly tight.
    assert exact - bound < 0.15


def _quadrature_log_likelihood(model: VAE, x: np.ndarray) -> np.ndarray:
    grid = np.linspace(-8, 8, 4001)
    probs = model.mean(grid[:, None])  # (g, d)
    log_lik = x @ np.log(probs).T + (1 - x) @ np.log1p(-probs).T  # (n, g)
    log_joint = log_lik - 0.5 * (grid**2 + np.log(2 * np.pi))
    top = log_joint.max(axis=1, keepdims=True)
    return np.log(np.exp(log_joint - top).sum(axis=1) * (grid[1] - grid[0])) + top[:, 0]


def test_tiny_bernoulli_vae_matches_quadrature() -> None:
    patterns = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 0]], dtype=float)
    data = np.repeat(patterns, 20, axis=0)
    model = VAE(4, 1, hidden=(8,), rng=0)
    train_vae(model, data, 400, lr=0.03)
    exact = _quadrature_log_likelihood(model, patterns)
    every = np.array([[(i >> b) & 1 for b in range(4)] for i in range(16)], dtype=float)
    assert np.allclose(np.exp(_quadrature_log_likelihood(model, every)).sum(), 1.0)
    mc = iwae_bound(model, patterns, k=4000, seed=1)
    bound = elbo(model, patterns, n_samples=4000, seed=1)
    assert np.all(bound < exact)
    assert np.abs(mc - exact).max() < 0.02


def test_gaussian_kl_matches_monte_carlo_and_gradients() -> None:
    rng = np.random.default_rng(0)
    mean, log_var = np.array([[0.5, -1.0]]), np.array([[0.3, -0.7]])
    eps = rng.standard_normal((200_000, 2))
    z = mean + np.exp(0.5 * log_var) * eps
    log_q = -0.5 * (eps**2 + log_var + np.log(2 * np.pi)).sum(axis=1)
    log_p = -0.5 * (z**2 + np.log(2 * np.pi)).sum(axis=1)
    kl = gaussian_kl(nn.Tensor(mean), nn.Tensor(log_var)).data[0]
    assert abs((log_q - log_p).mean() - kl) < 0.01
    inputs = [nn.Tensor(mean, requires_grad=True), nn.Tensor(log_var, requires_grad=True)]
    assert nn.gradcheck(gaussian_kl, inputs).passed


def test_reparameterized_gradient_matches_finite_differences() -> None:
    eps = np.array([0.3, -1.2])
    inputs = [nn.Tensor([0.1, 0.4], requires_grad=True), nn.Tensor([-0.2, 0.5], requires_grad=True)]
    assert nn.gradcheck(lambda m, v: reparameterize(m, v, eps) ** 2, inputs).passed


def test_iwae_training_and_annealing_schedule() -> None:
    x = (np.random.default_rng(0).random((64, 4)) < 0.3).astype(float)
    model = VAE(4, 2, hidden=(8,), rng=0)
    r = train_vae(model, x, 100, lr=0.03, objective="iwae", k=4, beta=lambda s: kl_annealing(s, 50))
    assert r.beta[0] == 0.0 and r.beta[-1] == 1.0 and r.beta[25] == 0.5
    assert r.losses[-20:].mean() < r.losses[:20].mean()
    assert 0 <= active_units(model, x) <= 2
    assert model.sample(3, seed=0).shape == (3, 4)


def test_validation() -> None:
    with pytest.raises(ValueError, match="likelihood"):
        VAE(4, 2, likelihood="poisson")
    model = VAE(4, 2, rng=0)
    with pytest.raises(ValueError, match="objective"):
        train_vae(model, np.zeros((4, 4)), 1, objective="vimco")
