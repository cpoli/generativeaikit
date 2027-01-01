"""Hashing, low-rank projection and random features, and rank collapse."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.attention import (
    linformer_attention,
    lsh_buckets,
    lsh_mask,
    orthogonal_gaussians,
    performer_attention,
    positive_features,
    rank_collapse,
    rank_one_distance,
)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def test_lsh_ignores_length_and_separates_opposites() -> None:
    x = np.random.default_rng(0).normal(size=(10, 6))
    b = lsh_buckets(x, 8, rounds=3, rng=0)
    assert b.shape == (3, 10) and b.min() >= 0 and b.max() < 8
    assert np.array_equal(lsh_buckets(5.0 * x, 8, rounds=3, rng=0), b)
    assert np.array_equal(lsh_buckets(-x, 8, rounds=3, rng=0), (b + 4) % 8)
    with pytest.raises(ValueError, match="even"):
        lsh_buckets(x, 7)


def test_lsh_mask_keeps_pairs_that_share_a_bucket_in_any_round() -> None:
    blocked = lsh_mask([[0, 0, 1], [2, 3, 3]])
    assert np.array_equal(~blocked, [[True, True, False], [True, True, True], [False, True, True]])


def test_linformer_with_identity_projections_is_full_attention() -> None:
    q, k, v = np.random.default_rng(0).normal(size=(3, 7, 4))
    exact = _softmax(q @ k.T / 2.0) @ v
    assert np.allclose(linformer_attention(q, k, v, np.eye(7), np.eye(7)), exact, rtol=1e-6)


def test_orthogonal_gaussians_are_orthogonal_within_a_block() -> None:
    w = orthogonal_gaussians(10, 4, rng=0)
    gram = w[:4] @ w[:4].T
    assert w.shape == (10, 4)
    assert np.allclose(gram - np.diag(np.diag(gram)), 0.0, atol=1e-10)


def test_performer_features_estimate_the_kernel_and_attention() -> None:
    g = np.random.default_rng(0)
    q, k, v = 0.5 * g.normal(size=(3, 8, 4))
    omega = orthogonal_gaussians(40_000, 4, rng=1)
    kernel = positive_features(q, omega) @ positive_features(k, omega).T
    assert np.allclose(kernel, np.exp(q @ k.T), rtol=0.1)
    exact = _softmax(q @ k.T / 2.0) @ v
    assert np.allclose(performer_attention(q, k, v, omega), exact, atol=0.03)


def test_causal_performer_matches_growing_prefixes() -> None:
    q, k, v = np.random.default_rng(0).normal(size=(3, 6, 4))
    omega = orthogonal_gaussians(16, 4, rng=0)
    out = performer_attention(q, k, v, omega, causal=True)
    for t in range(6):
        prefix = performer_attention(q[t : t + 1], k[: t + 1], v[: t + 1], omega)
        assert np.allclose(out[t], prefix[0], rtol=1e-6)


def test_rank_one_distance_limits() -> None:
    row = np.arange(1.0, 5.0)
    assert np.isclose(rank_one_distance(np.tile(row, (3, 1))), 0.0, atol=1e-12)
    assert np.isclose(rank_one_distance(np.stack([row, -row])), 1.0, rtol=1e-6)


def test_attention_alone_collapses_and_a_skip_connection_prevents_it() -> None:
    bare, skip = rank_collapse(5), rank_collapse(5, skip=True)
    assert bare.shape == (6,) and bare[-1] < 1e-10
    assert skip.min() > 0.5
    with pytest.raises(ValueError, match="divisible"):
        rank_collapse(2, d_model=8, n_heads=3)
