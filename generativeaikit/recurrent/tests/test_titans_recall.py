"""Tests for the Titans memory and the associative-recall comparisons."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import recurrent as rc


def _seq(
    T: int = 12, d: int = 4, dv: int = 3, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(T, d))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    return rng.normal(size=(T, d)), k, rng.normal(size=(T, dv))


def test_titans_without_momentum_or_forgetting_is_the_delta_rule() -> None:
    q, k, v = _seq()
    res = rc.titans_linear(q, k, v, eta=0.0, theta=0.7, alpha=0.0)
    ref = rc.delta_rule_recurrent(q, k, v, beta=0.7)
    assert np.allclose(res.outputs, ref.outputs)


def test_titans_surprise_and_loss_match_hand_computation() -> None:
    q, k, v = _seq(T=2)
    res = rc.titans_linear(q, k, v, eta=0.5, theta=0.3, alpha=0.1)
    # step 0: memory is zero, error is -v0
    assert abs(res.losses[0] - 0.5 * v[0] @ v[0]) < 1e-10
    assert abs(res.surprise[0] - np.linalg.norm(k[0]) * np.linalg.norm(v[0])) < 1e-10
    M = 0.9 * np.zeros((4, 3)) + (-0.3 * np.outer(k[0], -v[0]))
    err = k[1] @ M - v[1]
    assert abs(res.losses[1] - 0.5 * err @ err) < 1e-10


def test_titans_mlp_linear_memory_matches_closed_form() -> None:
    q, k, v = _seq()
    a = rc.titans_mlp(q, k, v, hidden=None, eta=0.8, theta=0.4, alpha=0.05)
    b = rc.titans_linear(q, k, v, eta=0.8, theta=0.4, alpha=0.05)
    assert np.allclose(a.outputs, b.outputs)
    assert np.allclose(a.surprise, b.surprise)
    assert np.allclose(a.losses, b.losses)


def test_titans_deep_memory_learns_on_a_repeated_pass() -> None:
    _, k, v = _seq(T=6)
    kk, vv = np.tile(k, (8, 1)), np.tile(v, (8, 1))
    res = rc.titans_mlp(kk, kk, vv, hidden=16, eta=0.5, theta=0.2, seed=1)
    assert res.losses[-6:].mean() < 0.5 * res.losses[:6].mean()
    assert res.surprise[-6:].mean() < res.surprise[:6].mean()


def test_titans_validation() -> None:
    q, k, v = _seq()
    with pytest.raises(ValueError):
        rc.titans_linear(q, k, v, eta=1.5)
    with pytest.raises(ValueError):
        rc.titans_mlp(q, k, v, hidden=0)


def test_memory_read_methods_on_orthonormal_keys() -> None:
    K = np.eye(4)
    V = np.arange(16.0).reshape(4, 4)
    for m in ("softmax", "additive", "delta"):
        out = rc.memory_read(m, K, V, K[2], beta=200.0)
        assert np.allclose(out, V[2], atol=1e-6)
    # EFLA writes with rate 1 - e^{-1} on unit keys
    assert np.allclose(rc.memory_read("efla", K, V, K[2]), (1 - np.exp(-1)) * V[2])
    # retention decays the first of 4 writes by gamma^3
    assert np.allclose(rc.memory_read("retention", K, V, K[0], gamma=0.5), 0.125 * V[0])
    # normalized linear attention is a convex combination of the values
    out = rc.memory_read("linear", K, V, K[0])
    w = rc.feature_map(K) @ rc.feature_map(K[0])
    assert np.allclose(out, (w / w.sum()) @ V)


def test_memory_read_validation() -> None:
    K = np.eye(3)
    with pytest.raises(ValueError, match="method"):
        rc.memory_read("lstm", K, K, K[0])
    with pytest.raises(ValueError, match="mismatched"):
        rc.memory_read("delta", K, K[:2], K[0])
    with pytest.raises(ValueError, match="mismatched"):
        rc.memory_read("delta", K, K, np.ones(2))


def test_softmax_recalls_where_linear_memories_saturate() -> None:
    c = rc.recall_vs_pairs((4, 48), d=16, n=24)
    assert c.x.tolist() == [4, 48]
    assert np.all(c.of("softmax") == 1.0)
    for m in ("additive", "delta", "efla", "retention"):
        assert c.of(m)[0] >= 0.9 and c.of(m)[1] < 0.8
    assert c.of("linear")[1] < 0.3


def test_retention_forgets_distant_pairs() -> None:
    c = rc.recall_vs_distance(16, (0, 15), n=24, methods=("softmax", "retention"))
    assert c.of("softmax").tolist() == [1.0, 1.0]
    assert c.of("retention")[0] == 1.0 and c.of("retention")[1] < 0.3


def test_induction_softmax_succeeds_and_recurrent_memories_degrade() -> None:
    c = rc.induction_vs_length((8, 64), n=24, methods=("softmax", "delta", "retention"))
    assert np.all(c.of("softmax") == 1.0)
    assert c.of("delta")[1] < c.of("delta")[0]
    assert c.of("retention")[1] < 0.4


def test_recall_validation() -> None:
    with pytest.raises(ValueError):
        rc.recall_vs_pairs((), n=2)
    with pytest.raises(ValueError):
        rc.recall_vs_pairs((2,), methods=("lstm",))
    with pytest.raises(ValueError):
        rc.recall_vs_distance(4, (4,))
    with pytest.raises(ValueError):
        rc.recall_vs_distance(4, ())
    with pytest.raises(ValueError):
        rc.induction_vs_length(())
    with pytest.raises(KeyError):
        rc.recall_vs_pairs((2,), n=2, methods=("softmax",)).of("delta")
    assert np.allclose(np.linalg.norm(rc.key_embeddings(5, 3, 0), axis=1), 1.0)
