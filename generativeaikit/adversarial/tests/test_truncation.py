"""Tests for the truncation trick."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.adversarial import (
    pairwise_diversity,
    truncate_w,
    truncated_normal,
    truncated_normal_variance,
)


@pytest.mark.parametrize("a", [0.25, 0.5, 1.0, 2.0])
def test_truncated_normal_variance_matches_samples(a: float) -> None:
    z = truncated_normal((200_000,), a, rng=0)
    assert np.abs(z).max() <= a
    assert abs(z.var() - truncated_normal_variance(a)) < 0.01 * truncated_normal_variance(a) + 1e-4


def test_truncated_normal_variance_limits() -> None:
    # small a: uniform on [-a, a] has variance a^2 / 3
    assert abs(truncated_normal_variance(1e-3) - 1e-6 / 3) < 1e-10
    assert abs(truncated_normal_variance(50.0) - 1.0) < 1e-10
    with pytest.raises(ValueError):
        truncated_normal_variance(0.0)
    with pytest.raises(ValueError):
        truncated_normal((3,), -1.0)


def test_truncate_w_interpolates() -> None:
    w, mean = np.array([[1.0, 2.0], [3.0, -1.0]]), np.array([0.5, 0.5])
    assert np.allclose(truncate_w(w, mean, 1.0), w)
    assert np.allclose(truncate_w(w, mean, 0.0), [mean, mean])
    assert np.allclose(truncate_w(w, mean, 0.5), (w + mean) / 2)
    with pytest.raises(ValueError):
        truncate_w(w, mean, 1.5)


def test_pairwise_diversity_and_truncation_tradeoff() -> None:
    x = np.random.default_rng(0).normal(size=(6, 2, 2))
    flat = x.reshape(6, -1)
    expected = np.mean(
        [np.linalg.norm(flat[i] - flat[j]) for i in range(6) for j in range(i + 1, 6)]
    )
    assert abs(pairwise_diversity(x) - expected) < 1e-10
    divs = [pairwise_diversity(truncated_normal((200, 4), a, rng=1)) for a in (0.25, 1.0, 3.0)]
    assert divs[0] < divs[1] < divs[2]
    with pytest.raises(ValueError, match="2 samples"):
        pairwise_diversity(np.zeros((1, 3)))
