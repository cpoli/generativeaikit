"""Tests for soft targets, the distillation loss and MUNGE pseudo-data."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def logits(seed: int, shape: tuple[int, int] = (4, 5)) -> np.ndarray:
    z = np.random.default_rng(seed).normal(size=shape)
    return z - z.mean(axis=1, keepdims=True)


def test_distillation_gradient_closed_form_and_gradcheck() -> None:
    z, v = logits(0), logits(1)
    T = 3.0
    s = nn.Tensor(z, requires_grad=True)
    ef.distillation_loss(s, v, temperature=T).backward()
    expected = T * (ef.soft_targets(z, T) - ef.soft_targets(v, T)) / z.shape[0]
    assert np.allclose(s.grad, expected)
    y = np.array([0, 1, 2, 3])
    assert nn.gradcheck(
        lambda t: ef.distillation_loss(t, v, 2.0, 0.3, y), [nn.Tensor(z, True)]
    ).passed


def test_high_temperature_is_logit_matching() -> None:
    z, v = logits(2), logits(3)
    s = nn.Tensor(z, requires_grad=True)
    T = 1e5
    ef.distillation_loss(s, v, temperature=T).backward()
    # Hinton et al. eq. 3: dC/dz -> (z - v) / (K T^2); the loss carries T^2 and a 1/N mean.
    assert np.allclose(s.grad * z.shape[0], (z - v) / z.shape[1], atol=1e-5)


def test_alpha_zero_is_cross_entropy_and_validation() -> None:
    z, v, y = logits(4), logits(5), np.array([1, 0, 4, 2])
    loss = ef.distillation_loss(nn.Tensor(z), v, temperature=5.0, alpha=0.0, targets=y)
    assert abs(loss.item() - nn.cross_entropy(nn.Tensor(z), y).item()) < 1e-12
    with pytest.raises(ValueError):
        ef.distillation_loss(nn.Tensor(z), v, alpha=0.5)
    with pytest.raises(ValueError):
        ef.distillation_loss(nn.Tensor(z[0]), v[0])
    with pytest.raises(ValueError):
        ef.soft_targets(z, 0.0)


def test_munge_limits_and_determinism() -> None:
    x = np.random.default_rng(0).normal(size=(10, 3))
    assert np.array_equal(ef.munge(x, 25, p=0.0), np.concatenate([x, x, x])[:25])
    near = x[
        np.argmin(np.where(np.eye(10) > 0, np.inf, np.sum((x[:, None] - x[None]) ** 2, -1)), axis=1)
    ]
    tight = ef.munge(x, 10, p=1.0, s=1e9)
    assert np.allclose(tight, near, atol=1e-6)
    assert np.array_equal(ef.munge(x, 7, seed=3), ef.munge(x, 7, seed=3))
    assert ef.munge(x, 0).shape == (0, 3)
    with pytest.raises(ValueError):
        ef.munge(x[:1], 3)
