"""Tests for progressive growing: fade-in, minibatch stddev, pooling and the schedule."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.adversarial import (
    ProgressiveDiscriminator,
    ProgressiveGenerator,
    avg_pool,
    fade_in,
    minibatch_stddev,
    train_progressive,
)


def test_avg_pool_matches_loop_and_gradcheck() -> None:
    x = np.random.default_rng(0).normal(size=(2, 3, 4, 6))
    expected = np.zeros((2, 3, 2, 3))
    for i in range(2):
        for j in range(3):
            expected[:, :, i, j] = x[:, :, 2 * i : 2 * i + 2, 2 * j : 2 * j + 2].mean(axis=(2, 3))
    assert np.allclose(avg_pool(nn.Tensor(x)).data, expected)
    assert nn.gradcheck(lambda t: avg_pool(t).sum(), [nn.Tensor(x, True)]).passed


def test_fade_in_endpoints_and_validation() -> None:
    rng = np.random.default_rng(1)
    low, high = rng.normal(size=(2, 1, 2, 2)), rng.normal(size=(2, 1, 4, 4))
    up = low.repeat(2, axis=2).repeat(2, axis=3)
    assert np.allclose(fade_in(nn.Tensor(low), nn.Tensor(high), 0.0).data, up)
    assert np.allclose(fade_in(nn.Tensor(low), nn.Tensor(high), 1.0).data, high)
    mid = fade_in(nn.Tensor(low), nn.Tensor(high), 0.3).data
    assert np.allclose(mid, 0.7 * up + 0.3 * high)
    with pytest.raises(ValueError):
        fade_in(nn.Tensor(low), nn.Tensor(high), 1.5)


def test_minibatch_stddev_matches_numpy_and_detects_collapse() -> None:
    x = np.random.default_rng(2).normal(size=(5, 2, 3, 3))
    out = minibatch_stddev(nn.Tensor(x)).data
    assert out.shape == (5, 3, 3, 3)
    assert np.allclose(out[:, :2], x)
    assert np.allclose(out[:, 2], np.sqrt(x.var(axis=0) + 1e-8).mean())
    collapsed = minibatch_stddev(nn.Tensor(np.repeat(x[:1], 5, axis=0))).data
    assert np.allclose(collapsed[:, 2], 1e-4)
    assert nn.gradcheck(lambda t: (minibatch_stddev(t) ** 2).sum(), [nn.Tensor(x, True)]).passed


def test_generator_fade_endpoints() -> None:
    G = ProgressiveGenerator(3, levels=3, width=4, rng=0)
    z = nn.Tensor(np.random.default_rng(3).normal(size=(2, 3)))
    assert G(z, 0).shape == (2, 1, 4, 4)
    assert G(z, 2).shape == (2, 1, 16, 16)
    # alpha = 0: the upsampled output of the previous level's to-RGB head
    low = G(z, 1).data.repeat(2, axis=2).repeat(2, axis=3)
    assert np.allclose(G(z, 2, 0.0).data, low)
    assert np.allclose(G(z, 2, 1.0).data, G(z, 2).data)
    assert not np.allclose(G(z, 2, 0.5).data, low)


def test_discriminator_fade_endpoints() -> None:
    D = ProgressiveDiscriminator(levels=2, width=4, rng=0)
    x = np.random.default_rng(4).normal(size=(3, 1, 8, 8))
    pooled = avg_pool(nn.Tensor(x))
    assert np.allclose(D(nn.Tensor(x), 1, 0.0).data, D(pooled, 0).data)
    assert np.allclose(D(nn.Tensor(x), 1, 0.999999).data, D(nn.Tensor(x), 1).data, atol=1e-4)
    assert D(nn.Tensor(x), 1, 0.5).shape == (3,)
    with pytest.raises(ValueError):
        ProgressiveDiscriminator(levels=0)
    with pytest.raises(ValueError):
        ProgressiveGenerator(2, levels=0)


def test_train_progressive_schedule_and_learning() -> None:
    images = np.zeros((32, 1, 8, 8))
    images[:, :, 2:6, 2:6] = 1.0
    r = train_progressive(images, 4, levels=2, steps_per_phase=40, batch=8, width=4, seed=0)
    assert r.resolution.tolist() == [4] * 40 + [8] * 80
    assert np.allclose(r.alpha[:40], 1.0)
    assert np.allclose(r.alpha[40:80], np.arange(1, 41) / 40)
    assert np.allclose(r.alpha[80:], 1.0)
    assert [s.shape for s in r.samples] == [(16, 1, 4, 4), (16, 1, 8, 8)]
    assert np.all(np.isfinite(r.d_losses)) and np.all(np.isfinite(r.g_losses))
    # the generator moves towards the bright centre square at 8x8
    centre = r.samples[1][:, 0, 2:6, 2:6].mean()
    border = r.samples[1][:, 0, :2, :].mean()
    assert centre > border


def test_train_progressive_validation() -> None:
    with pytest.raises(ValueError, match="8x8"):
        train_progressive(np.zeros((4, 1, 4, 4)), levels=2, steps_per_phase=1)
    with pytest.raises(ValueError):
        train_progressive(np.zeros((4, 4, 4)), levels=1, steps_per_phase=1)
    with pytest.raises(ValueError):
        train_progressive(np.zeros((4, 1, 4, 4)), levels=1, steps_per_phase=0)
