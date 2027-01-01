"""Tests for the models added with the 1996-2016 history entries."""

import numpy as np
import pytest

from generativeaikit import autoencoders as ae
from generativeaikit import neural as nn
from generativeaikit.autoencoders.utils.linalg import pca
from generativeaikit.datasets import digits


@pytest.fixture(scope="module")
def images():
    """A few flattened digits, with their labels."""
    data = digits(300, size=8, seed=0)
    return data.images.reshape(300, -1).astype(float), data.labels


# Sparse coding ---------------------------------------------------------------


def test_whitening_removes_correlations():
    raw = ae.dead_leaves_patches(2000, size=4, seed=0)
    assert raw.shape == (2000, 16)
    white = ae.whiten(raw, ridge=1e-9)
    assert np.allclose(np.cov(white.T, bias=True), np.eye(16), atol=1e-3)


def test_sparse_codes_soft_threshold_for_an_orthonormal_dictionary():
    x = np.array([[2.0, -0.3, -1.5]])
    codes = ae.sparse_codes(x, np.eye(3), penalty=0.5, steps=200)
    assert np.allclose(codes, [[1.5, 0.0, -1.0]], rtol=1e-6)


def test_sparse_coding_learns_unit_atoms_and_lowers_the_objective():
    x = ae.whiten(ae.dead_leaves_patches(500, size=4, seed=0))
    model = ae.train_sparse_coding(x, n_atoms=16, penalty=0.5, steps=100, seed=0)
    assert model.dictionary.shape == (16, 16)
    assert np.all(np.linalg.norm(model.dictionary, axis=1) <= 1 + 1e-6)
    assert model.losses[-20:].mean() < model.losses[:5].mean()


# Probabilistic PCA -----------------------------------------------------------


@pytest.fixture(scope="module")
def factors():
    """Five features driven by two factors."""
    rng = np.random.default_rng(0)
    return rng.normal(size=(400, 2)) @ rng.normal(size=(2, 5)) + 0.5 * rng.normal(size=(400, 5))


def test_ppca_noise_is_the_mean_discarded_variance(factors):
    model = ae.fit_ppca(factors, 2)
    spectrum = np.linalg.eigvalsh(np.cov(factors.T, bias=True))
    assert np.isclose(model.noise_var, spectrum[:3].mean(), rtol=1e-6)


def test_ppca_em_reaches_the_closed_form(factors):
    exact = ae.fit_ppca(factors, 2)
    model, curve = ae.fit_ppca_em(factors, 2, steps=300, seed=0)
    assert np.allclose(model.weights @ model.weights.T, exact.weights @ exact.weights.T, atol=1e-4)
    assert np.all(np.diff(curve) > -1e-9)


def test_ppca_posterior_shrinks_and_samples_match(factors):
    model = ae.fit_ppca(factors, 2)
    mean = ae.ppca_posterior(model, factors)[0]
    w = model.weights
    projection = (factors - model.mean) @ w @ np.linalg.inv(w.T @ w)
    assert (mean**2).sum() < (projection**2).sum()
    drawn = ae.ppca_sample(model, 50_000, seed=0)
    covariance = w @ w.T + model.noise_var * np.eye(5)
    assert np.allclose(np.cov(drawn.T), covariance, atol=0.1)


def test_ppca_rejects_too_many_latents(factors):
    with pytest.raises(ValueError, match="latent_dim must be smaller"):
        ae.fit_ppca(factors, 5)


# Deep autoencoder ------------------------------------------------------------


def test_unrolled_network_mirrors_the_stack(images):
    x, _ = images
    stack = ae.pretrain_stack(x, (16, 4), steps=30, seed=0)
    model = ae.unroll(stack)
    hidden = 1 / (1 + np.exp(-(x @ stack.layers[0].weights + stack.layers[0].hidden_bias)))
    code = 1 / (1 + np.exp(-(hidden @ stack.layers[1].weights + stack.layers[1].hidden_bias)))
    logits = model.encode(x)
    assert model.reconstruct(x).shape == x.shape
    assert np.allclose(logits, code, rtol=1e-6) or np.allclose(
        1 / (1 + np.exp(-logits)), code, rtol=1e-6
    )


def test_pretraining_beats_a_random_start(images):
    x, _ = images
    deep = ae.unroll(ae.pretrain_stack(x, (32, 16, 3), steps=300, seed=0))
    scratch = ae.Autoencoder((64, 32, 16, 3), activation="sigmoid", output="bernoulli", rng=0)
    a, b = (ae.train_autoencoder(m, x, steps=200, lr=3e-3, seed=0) for m in (deep, scratch))
    assert a.losses[-20:].mean() < b.losses[-20:].mean()


# Conditional VAE -------------------------------------------------------------


def test_unlabelled_bound_is_the_class_average(images):
    x, _ = images
    model = ae.ConditionalVAE(64, 3, latent_dim=2, hidden=(8,), rng=0)
    eps = np.random.default_rng(0).normal(size=(5, 2))
    q = model.classify(x[:5])
    each = np.stack([model.bound(x[:5], np.full(5, c), eps).data for c in range(3)], axis=1)
    expected = (q * (each - np.log(q))).sum(axis=1)
    assert np.allclose(model.unlabelled_bound(x[:5], eps).data, expected, rtol=1e-6)


@pytest.mark.parametrize("semi", [False, True])
def test_conditional_vae_trains(images, semi):
    x, labels = images
    model = ae.ConditionalVAE(64, 10, latent_dim=2, hidden=(16,), rng=0)
    run = ae.train_conditional_vae(
        model, x, labels, steps=150, unlabelled=x if semi else None, lr=1e-2, seed=0
    )
    assert run.losses[-10:].mean() < run.losses[:10].mean()
    assert model.sample(np.array([1, 7]), seed=0).shape == (2, 64)


def test_conditional_vae_rejects_unknown_labels():
    model = ae.ConditionalVAE(4, 3, latent_dim=1, rng=0)
    with pytest.raises(ValueError, match="labels must lie in"):
        model.sample(np.array([3]))


# Gumbel-softmax --------------------------------------------------------------


def test_gumbel_samples_follow_the_softmax():
    logits = np.array([1.0, 0.0, -1.0])
    noise = ae.gumbel_noise((100_000, 3), seed=0)
    y = ae.gumbel_softmax(nn.Tensor(np.tile(logits, (100_000, 1))), noise, 0.5, hard=True).data
    assert np.allclose(y.sum(axis=1), 1.0, rtol=1e-6)
    assert np.allclose(y.mean(axis=0), np.exp(logits) / np.exp(logits).sum(), atol=0.01)


def test_score_gradient_is_unbiased_and_the_relaxed_one_quieter():
    logits, target = np.array([1.0, 0.0, -1.0]), np.array([0.2, 0.5, 0.3])
    exact = ae.exact_categorical_gradient(logits, target)
    runs = {
        m: ae.categorical_gradients(logits, target, 50_000, method=m, seed=0)
        for m in ("score", "gumbel", "straight-through")
    }
    assert np.allclose(runs["score"].mean(axis=0), exact, atol=0.01)
    assert runs["gumbel"].var() < runs["score"].var()
    assert runs["straight-through"].shape == (50_000, 3)
    with pytest.raises(ValueError, match="method must be"):
        ae.categorical_gradients(logits, target, 10, method="exact")


# Adversarial and Wasserstein autoencoders ------------------------------------


def test_mmd_is_near_zero_only_for_equal_distributions():
    rng = np.random.default_rng(0)
    a, b = nn.Tensor(rng.normal(size=(400, 2))), nn.Tensor(rng.normal(size=(400, 2)))
    assert abs(ae.mmd(a, b).item()) < 0.01 < ae.mmd(a, b + 1.0, scale=2.0).item()
    with pytest.raises(ValueError, match="at least two samples"):
        ae.mmd(a[:1], b)


@pytest.mark.parametrize("method", ["mmd", "adversarial"])
@pytest.mark.parametrize("output", ["bernoulli", "gaussian"])
def test_wae_trains_and_samples(images, method, output):
    x, _ = images
    model = ae.Autoencoder((64, 16, 2), output=output, rng=0)
    run = ae.train_wae(model, x, steps=80, method=method, seed=0)
    assert run.reconstruction[-10:].mean() < run.reconstruction[:5].mean()
    assert run.prior_matching.shape == (80,)
    assert ae.sample_wae(model, 7, seed=0).shape == (7, 64)


def test_wae_rejects_bad_settings(images):
    model = ae.Autoencoder((64, 2), rng=0)
    with pytest.raises(ValueError, match="method must be"):
        ae.train_wae(model, images[0], steps=1, method="kl")
    with pytest.raises(ValueError, match="penalty must not be negative"):
        ae.train_wae(model, images[0], steps=1, penalty=-1.0)


# Ladder VAE ------------------------------------------------------------------


def test_precision_weighting_matches_the_product_of_gaussians():
    mean, log_var = ae.precision_weighted(
        *(nn.Tensor(np.array([v])) for v in (0.0, 0.0, 1.0, -np.log(3.0)))
    )
    assert np.allclose(mean.data, 0.75, rtol=1e-6)
    assert np.allclose(np.exp(log_var.data), 0.25, rtol=1e-6)


@pytest.mark.parametrize("top_down", [True, False])
def test_ladder_vae_trains(images, top_down):
    x, _ = images
    model = ae.LadderVAE(64, (4, 2), hidden=16, top_down=top_down, rng=0)
    before = model.bound(x, n_samples=2, seed=0)
    run = ae.train_ladder_vae(model, x, steps=150, warmup=50, seed=0)
    assert run.kl.shape == (150, 2)
    assert model.bound(x, n_samples=2, seed=0) > before
    assert model.sample(3, seed=0).shape == (3, 64)


def test_ladder_vae_needs_two_layers():
    with pytest.raises(ValueError, match="at least two layers"):
        ae.LadderVAE(8, (4,))


def test_principal_components_span_the_ppca_weights(factors):
    model = ae.fit_ppca(factors, 2)
    axes = pca(factors, 2)[0]
    assert np.allclose(axes @ axes.T @ model.weights, model.weights, rtol=1e-6)
