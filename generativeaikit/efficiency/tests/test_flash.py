"""Tests for online softmax and FlashAttention against naive attention."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import efficiency as ef


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def test_online_softmax_equals_safe_softmax_even_for_huge_logits() -> None:
    x = np.random.default_rng(0).normal(size=(3, 7)) * 400.0
    s = ef.online_softmax(x)
    assert np.allclose(s.probs, softmax(x), atol=1e-12, rtol=0)
    assert np.allclose(s.max, x.max(axis=-1))
    assert np.allclose(s.normalizer, np.exp(x - x.max(-1, keepdims=True)).sum(-1))
    for bad in [np.array(1.0), np.zeros((2, 0))]:
        with pytest.raises(ValueError):
            ef.online_softmax(bad)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(-50, 50), min_size=2, max_size=30), st.integers(1, 29))
def test_merging_chunk_statistics_equals_one_pass(values: list[float], cut: int) -> None:
    x = np.array(values)
    cut = min(cut, x.size - 1)
    a, b = ef.online_softmax(x[:cut]), ef.online_softmax(x[cut:])
    m, d = ef.merge_softmax_stats(a.max, a.normalizer, b.max, b.normalizer)
    full = ef.online_softmax(x)
    assert abs(float(m) - float(full.max)) < 1e-12
    assert abs(float(d) - float(full.normalizer)) < 1e-10 * float(full.normalizer)
    # Commutative, and the empty chunk (-inf, 0) is the identity.
    m2, d2 = ef.merge_softmax_stats(b.max, b.normalizer, a.max, a.normalizer)
    assert float(m2) == float(m) and abs(float(d2) - float(d)) < 1e-12 * float(d)
    me, de = ef.merge_softmax_stats(m, d, np.array(-np.inf), np.array(0.0))
    assert float(me) == float(m) and float(de) == float(d)


def test_merging_two_empty_chunks_stays_empty() -> None:
    m, d = ef.merge_softmax_stats(*(np.array(v) for v in [-np.inf, 0.0, -np.inf, 0.0]))
    assert np.isneginf(m) and float(d) == 0.0


@settings(max_examples=25, deadline=None)
@given(
    st.integers(1, 33),
    st.integers(1, 8),
    st.integers(1, 12),
    st.integers(1, 12),
    st.booleans(),
    st.integers(0, 10_000),
)
def test_flash_attention_equals_naive_to_1e12(
    n: int, d: int, bq: int, bk: int, causal: bool, seed: int
) -> None:
    q, k, v = np.random.default_rng(seed).normal(size=(3, 2, n, d)) * 3.0
    a = ef.flash_attention(q, k, v, bq, bk, causal)
    b = ef.naive_attention(q, k, v, causal)
    assert np.max(np.abs(a.out - b.out)) < 1e-12
    assert np.max(np.abs(a.lse - b.lse)) < 1e-12


def test_naive_attention_matches_softmax_formula_and_traffic() -> None:
    q, k, v = np.random.default_rng(1).normal(size=(3, 10, 4))
    r = ef.naive_attention(q, k, v)
    assert np.allclose(r.out, softmax(q @ k.T / 2.0) @ v)
    n, d = 10, 4
    assert r.reads == 3 * n * d + 2 * n * n and r.writes == 2 * n * n + n * d + n


def test_flash_traffic_formula_and_quadratic_saving() -> None:
    n, d = 256, 16
    br, bc = ef.block_sizes(4096, d)
    q, k, v = np.random.default_rng(2).normal(size=(3, n, d))
    flash = ef.flash_attention(q, k, v, br, bc)
    tc = math.ceil(n / bc)
    assert flash.reads == 2 * n * d + tc * n * (2 * d + 2)
    assert flash.writes == tc * n * (d + 2)
    assert flash.traffic < ef.naive_attention(q, k, v).traffic / 4
    # Doubling the SRAM halves the Q-side traffic (Theorem 2: N^2 d^2 / M).
    big = ef.flash_attention(q, k, v, *ef.block_sizes(8192, d))
    assert abs((big.traffic - 2 * n * d) / (flash.traffic - 2 * n * d) - 0.5) < 0.02


def test_shape_and_block_validation() -> None:
    x = np.zeros((4, 2))
    with pytest.raises(ValueError):
        ef.naive_attention(x, x, np.zeros((4, 3)))
    with pytest.raises(ValueError):
        ef.flash_attention(np.zeros(4), np.zeros(4), np.zeros(4))
    with pytest.raises(ValueError):
        ef.flash_attention(x, x, x, block_q=0)
    with pytest.raises(ValueError):
        ef.block_sizes(0, 4)
