"""Tests for magnitude pruning, OBD, OBS, SparseGPT, weight sharing and Huffman coding."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import efficiency as ef


def layer(seed: int = 0, n_in: int = 12, n_out: int = 5) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    X = r.normal(size=(200, n_in)) @ r.normal(size=(n_in, n_in))
    return r.normal(size=(n_in, n_out)), X


def test_magnitude_mask_counts_and_validates() -> None:
    W = np.random.default_rng(0).normal(size=(10, 10))
    keep = ef.magnitude_mask(W, 0.3)
    assert keep.sum() == 70
    assert np.abs(W[keep]).min() >= np.abs(W[~keep]).max()
    with pytest.raises(ValueError):
        ef.magnitude_mask(W, 1.5)


def test_obd_with_orthogonal_inputs_matches_sum_of_saliencies() -> None:
    # X^T X diagonal: the diagonal Hessian is exact and the error is the OBD sum.
    X = np.diag([1.0, 2.0, 3.0, 0.5])
    W = np.array([[1.0, -1.0], [0.4, 2.0], [0.2, 0.1], [3.0, 1.0]])
    res = ef.obd_prune(W, X, 0.5)
    pruned = res.weight == 0
    saliency = 0.5 * (2 * np.diag(X.T @ X))[:, None] * W**2
    assert abs(res.error - saliency[pruned].sum()) < 1e-10
    assert saliency[pruned].max() <= saliency[~pruned].min()


def test_magnitude_equals_obd_with_identity_inputs() -> None:
    W, _ = layer()
    X = np.eye(12)
    assert np.allclose(ef.magnitude_prune(W, X, 0.4).weight, ef.obd_prune(W, X, 0.4).weight)


def test_obs_single_removal_is_the_exact_least_squares_optimum() -> None:
    W, X = layer(1, n_in=6, n_out=3)
    res = ef.obs_prune(W, X, 1 / 6, damp=0.0)
    Hinv = np.linalg.inv(2 * X.T @ X)
    predicted = sum(min(0.5 * W[q, j] ** 2 / Hinv[q, q] for q in range(6)) for j in range(3))
    assert abs(res.error - predicted) < 1e-8 * predicted
    # Brute force: drop each input, refit the rest by least squares, take the best.
    brute = 0.0
    for j in range(3):
        best = np.inf
        for q in range(6):
            rest = [i for i in range(6) if i != q]
            coef = np.linalg.lstsq(X[:, rest], X @ W[:, j], rcond=None)[0]
            best = min(best, float(np.sum((X @ W[:, j] - X[:, rest] @ coef) ** 2)))
        brute += best
    assert abs(res.error - brute) < 1e-8 * brute
    assert np.all(np.sum(res.weight == 0, axis=0) == 1)


def test_obs_beats_obd_and_handles_dead_inputs() -> None:
    W, X = layer(2)
    assert ef.obs_prune(W, X, 0.5).error < ef.obd_prune(W, X, 0.5).error
    X[:, 4] = 0.0
    res = ef.obs_prune(W, X, 0.25)
    assert np.all(res.weight[4] == 0)
    assert np.all(np.sum(res.weight == 0, axis=0) == 3)


def test_sparsegpt_sparsity_zero_is_identity_and_beats_magnitude() -> None:
    W, X = layer(3, n_in=32, n_out=6)
    assert np.allclose(ef.sparsegpt_prune(W, X, 0.0).weight, W, atol=1e-12)
    res = ef.sparsegpt_prune(W, X, 0.5, block=8)
    assert np.mean(res.weight == 0) == 0.5
    assert res.error < 0.7 * ef.magnitude_prune(W, X, 0.5).error
    X[:, 0] = 0.0
    assert np.all(ef.sparsegpt_prune(W, X, 0.5).weight[0] == 0)


def test_sparsegpt_two_four_pattern() -> None:
    W, X = layer(4, n_in=16, n_out=4)
    res = ef.sparsegpt_prune(W, X, block=8, nm=(2, 4))
    zeros = (res.weight == 0).reshape(4, 4, 4).sum(axis=1)
    assert np.all(zeros == 2)
    for bad in [(3, 2), (2, 3), (0, 0)]:
        with pytest.raises(ValueError):
            ef.sparsegpt_prune(W, X, block=8, nm=bad)


def test_kmeans_share_recovers_clusters_and_respects_mask() -> None:
    W = np.array([[0.0, 0.1, 1.0], [1.1, -2.0, -2.1]])
    s = ef.kmeans_share(W, bits=2)
    assert np.max(np.abs(s.weight() - W)) <= 0.05 + 1e-12
    mask = np.abs(W) > 0.5
    m = ef.kmeans_share(W, bits=1, mask=mask)
    assert np.all(m.codes[~mask] == -1) and np.all(m.weight()[~mask] == 0)
    empty = ef.kmeans_share(W, mask=np.zeros_like(mask))
    assert np.all(empty.weight() == 0)
    with pytest.raises(ValueError):
        ef.kmeans_share(W, mask=mask[:1])
    with pytest.raises(ValueError):
        ef.kmeans_share(W, bits=17)


def test_kmeans_share_lloyd_does_not_increase_error() -> None:
    W = np.random.default_rng(5).normal(size=200)
    errors = [np.sum((ef.kmeans_share(W, 3, iters=i).weight() - W) ** 2) for i in [0, 1, 10]]
    assert errors[0] >= errors[1] >= errors[2]


@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(1, 50), min_size=2, max_size=12))
def test_huffman_is_complete_and_beats_fixed_length(counts: list[int]) -> None:
    c = np.array(counts)
    lengths = ef.huffman_lengths(c)
    assert abs(np.sum(2.0 ** -lengths.astype(float)) - 1.0) < 1e-10  # Kraft equality
    fixed = int(np.ceil(np.log2(len(counts))))
    assert np.sum(c * lengths) <= np.sum(c) * fixed
    # Shannon bound: average length within one bit of the entropy.
    p = c / c.sum()
    entropy = -np.sum(p * np.log2(p))
    assert entropy - 1e-9 <= np.sum(p * lengths) < entropy + 1


def test_huffman_edge_cases() -> None:
    assert ef.huffman_lengths(np.array([0, 5, 0])).tolist() == [0, 1, 0]
    assert ef.huffman_lengths(np.array([3, 0, 1])).tolist() == [1, 0, 1]
    for bad in [np.array([0, 0]), np.array([1, -1])]:
        with pytest.raises(ValueError):
            ef.huffman_lengths(bad)
