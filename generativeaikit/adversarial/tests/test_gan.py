"""The GAN game's closed forms, the unrolled gradient and the training loop's options."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn

probs = st.lists(st.integers(0, 9), min_size=2, max_size=6)


@given(probs, probs)
@settings(max_examples=40, deadline=None)
def test_value_at_the_optimal_discriminator_is_minus_log4_plus_2jsd(a, b):
    n = min(len(a), len(b))
    p, q = np.array(a[:n]), np.array(b[:n])
    if p.sum() == 0 or q.sum() == 0:
        return
    p, q = p / p.sum(), q / q.sum()
    d = adv.optimal_discriminator(p, q)
    v = adv.gan_value(d, p, q)
    assert abs(v - (-np.log(4) + 2 * adv.jensen_shannon(p, q))) < 1e-10
    # D* is the best response: any other discriminator does no better.
    other = np.clip(d + 0.1 * np.random.default_rng(n).normal(size=n), 1e-6, 1 - 1e-6)
    assert adv.gan_value(other, p, q) <= v + 1e-12


def test_jensen_shannon_is_bounded_by_log2():
    assert adv.jensen_shannon([0.5, 0.5], [0.5, 0.5]) == 0
    assert abs(adv.jensen_shannon([1, 0, 0], [0, 0.5, 0.5]) - np.log(2)) < 1e-12


def test_distribution_validation():
    with pytest.raises(ValueError, match="probability"):
        adv.jensen_shannon([0.5, 0.6], [0.5, 0.5])
    with pytest.raises(ValueError, match="probability"):
        adv.optimal_discriminator([0.5, 0.5], [1.5, -0.5])


def _tiny(seed=0):
    G = nn.MLP([2, 3, 2], activation="tanh", rng=seed)
    D = adv.Critic([2, 4, 1], activation="tanh", rng=seed + 1)
    rng = np.random.default_rng(seed)
    return G, D, rng.normal(size=(6, 2)), rng.normal(1.0, 0.5, size=(6, 2))


@pytest.mark.parametrize("loss", ["nonsaturating", "wasserstein"])
def test_unrolled_gradient_matches_finite_differences_of_the_surrogate(loss):
    G, D, z, x = _tiny()
    K, lr = 3, 0.5
    r = adv.unrolled_gradient(G, D, z, x, steps=K, lr=lr, loss=loss)
    assert abs(r.surrogate_loss - adv.unrolled_surrogate(G, D, z, x, K, lr, loss)) < 1e-12
    h = 1e-5
    for p, g in zip(G.parameters(), r.grads, strict=True):
        for idx in np.ndindex(p.data.shape):
            old = p.data[idx]
            p.data[idx] = old + h
            up = adv.unrolled_surrogate(G, D, z, x, K, lr, loss)
            p.data[idx] = old - h
            down = adv.unrolled_surrogate(G, D, z, x, K, lr, loss)
            p.data[idx] = old
            assert abs(g[idx] - (up - down) / (2 * h)) < 1e-6
    # the look-ahead term matters: it changes the gradient
    assert max(np.abs(a - b).max() for a, b in zip(r.grads, r.first_order, strict=True)) > 1e-4


def test_unrolled_gradient_restores_the_discriminator():
    G, D, z, x = _tiny(2)
    D.train()
    w = [p.data.copy() for p in D.parameters()]
    adv.unrolled_gradient(G, D, z, x, steps=2, lr=0.1)
    assert D.training and all(
        np.array_equal(a, p.data) for a, p in zip(w, D.parameters(), strict=True)
    )
    assert all(p.grad is None for p in G.parameters() + D.parameters())


def test_train_gan_learns_a_shifted_gaussian():
    G = adv.mlp_generator(1, data_dim=1, hidden=8, depth=1, rng=0)
    D = adv.Critic([1, 8, 1], rng=1)
    r = adv.train_gan(
        G, D, lambda rng, b: rng.normal(3.0, 0.5, size=(b, 1)), 1,
        steps=300, batch=64, lr_g=5e-3, lr_d=5e-3, snapshot_every=100, snapshot_size=500,
    )  # fmt: skip
    assert r.snapshot_steps.tolist() == [0, 100, 200, 300]
    assert abs(r.final_samples.mean() - 3.0) < 0.3 < abs(r.snapshots[0].mean() - 3.0)
    assert r.seconds > 0


@pytest.mark.parametrize(
    "options",
    [
        {"loss": "wasserstein", "n_critic": 2, "weight_clip": 0.05, "optimizer": "sgd"},
        {"loss": "wasserstein", "gradient_penalty": 1.0},
        {"loss": "hinge", "r1": 1.0},
        {"loss": "minimax", "unroll": 2},
        {"unroll": 1, "unroll_lr": 0.1, "snapshot_every": 3},
    ],
)
def test_train_gan_options_run(options):
    G = adv.mlp_generator(2, hidden=8, depth=1, rng=0)
    D = adv.Critic([2, 8, 1], rng=1)
    r = adv.train_gan(G, D, adv.mixture_sampler(), 2, steps=4, batch=16, snapshot_size=8, **options)
    assert np.isfinite(r.d_losses).all() and np.isfinite(r.g_losses).all()
    if "weight_clip" in options:
        assert max(np.abs(p.data).max() for p in D.parameters()) <= 0.05


def test_train_gan_conditional_images():
    def sample(rng, b):
        y = rng.integers(2, size=b)
        return np.where(y[:, None, None, None] == 1, 0.9, 0.1) * np.ones((b, 1, 4, 4)), y

    G = adv.ConvGenerator(3 + 2, size=4, width=4, rng=0)
    D = adv.ConvDiscriminator(size=4, channels=1 + 2, width=4, rng=1)
    r = adv.train_gan(G, D, sample, 3, steps=3, batch=8, num_classes=2, snapshot_size=4)
    assert r.final_samples.shape == (4, 1, 4, 4)


def test_train_gan_validates():
    G, D = adv.mlp_generator(2, hidden=4, depth=1), adv.Critic([2, 4, 1])
    s = adv.mixture_sampler()
    with pytest.raises(ValueError, match="loss"):
        adv.train_gan(G, D, s, 2, steps=1, loss="kl")
    with pytest.raises(ValueError, match="optimizer"):
        adv.train_gan(G, D, s, 2, steps=1, optimizer="rmsprop")
    with pytest.raises(ValueError, match="Critic"):
        adv.train_gan(G, adv.ConvDiscriminator(4), s, 2, steps=1, r1=1.0)
    with pytest.raises(ValueError, match="Critic"):
        adv.train_gan(G, D, s, 2, steps=1, gradient_penalty=1.0, num_classes=2)
    with pytest.raises(ValueError, match="unroll"):
        adv.train_gan(G, D, s, 2, steps=1, unroll=1, num_classes=2)


def test_mode_coverage_and_samplers():
    means = adv.mixture_means(8, 2.0)
    x = adv.mixture_sampler(8, 2.0, 0.05)(np.random.default_rng(0), 4000)
    cov = adv.mode_coverage(x, means, 0.05)
    # 2D Rayleigh: P(|x - mu| <= 3 sigma) = 1 - exp(-9 / 2)
    assert cov.covered == 8 and abs(cov.high_quality - (1 - np.exp(-4.5))) < 0.005
    collapsed = adv.mode_coverage(np.tile(means[3], (100, 1)), means, 0.05)
    assert collapsed.covered == 1 and collapsed.counts[3] == 100
    far = adv.mode_coverage(np.full((5, 2), 10.0), means, 0.05)
    assert far.covered == 0 and far.high_quality == 0
    empty = adv.mode_coverage(np.zeros((0, 2)), means, 0.05)
    assert empty.covered == 0 and empty.high_quality == 0


def test_one_hot_validates():
    with pytest.raises(ValueError, match="labels"):
        adv.one_hot([3], 3)
    assert adv.one_hot([], 2).shape == (0, 2)
