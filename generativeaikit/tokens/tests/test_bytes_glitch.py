"""Tests for the byte n-gram entropy model, BLT patching and glitch-token detection."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import tokens
from generativeaikit.tokens.core.base import GlitchReport, Patches
from generativeaikit.tokens.utils.gradcheck import numerical_gradient

# ---------------------------------------------------------------- byte n-gram


def test_next_byte_probs_closed_form() -> None:
    m = tokens.fit_byte_ngram(b"abab", order=2, smoothing=0.5)
    p = m.next_byte_probs(b"a")
    # After "a": "b" seen twice; add-0.5 over 256 bytes.
    assert abs(p[ord("b")] - 2.5 / (2 + 128)) < 1e-12
    assert abs(p.sum() - 1) < 1e-12


def test_backoff_to_unigram_for_unseen_context() -> None:
    m = tokens.fit_byte_ngram(b"aab", order=2, smoothing=1.0)
    p = m.next_byte_probs(b"z")  # "z" never seen: unigram counts a=2, b=1
    assert abs(p[ord("a")] - 3 / (3 + 256)) < 1e-12


def test_entropies_match_next_byte_probs() -> None:
    data = b"the cat sat on the mat " * 5
    m = tokens.fit_byte_ngram(data, order=3)
    h = m.entropies(data[:12])
    for t in (0, 1, 5, 11):
        p = m.next_byte_probs(data[:t])
        assert abs(h[t] - float(-(p * np.log2(p)).sum())) < 1e-10
    # Uniform smoothing alone has entropy 8 bits; any data lowers it.
    assert (h < 8).all()


def test_fit_byte_ngram_errors() -> None:
    with pytest.raises(ValueError):
        tokens.fit_byte_ngram(b"")
    with pytest.raises(ValueError):
        tokens.fit_byte_ngram(b"ab", order=8)


def test_entropy_patches_global_and_relative() -> None:
    data = b"the cat the hat the bat " * 20
    m = tokens.fit_byte_ngram(data, order=3)
    text = b"the cat the bat"
    p = tokens.entropy_patches(m, text, threshold=1.0)
    assert p.starts[0] == 0 and b"".join(p.split(text)) == text
    assert p.sizes.sum() == len(text)
    # Every cut is a position whose entropy exceeds the threshold.
    assert (p.entropies[p.starts[1:]] > 1.0).all()
    high = tokens.entropy_patches(m, text, threshold=100.0)
    assert high.starts.tolist() == [0]  # one patch
    rel = tokens.entropy_patches(m, text, threshold=0.0, relative=True)
    rise = np.diff(rel.entropies)
    assert set(rel.starts[1:].tolist()) == set((np.flatnonzero(rise > 0) + 1).tolist())
    empty = tokens.entropy_patches(m, b"", threshold=1.0)
    assert len(empty.starts) == 0 and empty.split(b"") == []


def test_patches_sizes() -> None:
    p = Patches(np.array([0, 3]), np.zeros(5), 5)
    assert p.sizes.tolist() == [3, 2]
    assert p.split(b"abcde") == [b"abc", b"de"]


# ---------------------------------------------------------------- glitch tokens


def test_bigram_loss_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(0)
    E, U = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    C = rng.integers(0, 3, (5, 5)).astype(float)
    C[4] = 0.0  # a token never used as context
    _, dE, dU = tokens.bigram_loss(E, U, C)
    assert np.allclose(dE, numerical_gradient(lambda: tokens.bigram_loss(E, U, C)[0], E))
    assert np.allclose(dU, numerical_gradient(lambda: tokens.bigram_loss(E, U, C)[0], U))
    assert np.allclose(dE[4], 0.0)


def test_unused_rows_decay_geometrically() -> None:
    ids = [0, 1, 2, 0, 1, 2] * 5
    m0 = tokens.train_bigram_lm(ids, 6, dim=4, steps=1, weight_decay=0.0)
    m = tokens.train_bigram_lm(ids, 6, dim=4, steps=100, lr=0.05, weight_decay=0.1)
    # Tokens 3-5 never occur as context: their input rows only see weight decay.
    ratio = np.linalg.norm(m.embed[3:], axis=1) / np.linalg.norm(m0.embed[3:], axis=1)
    assert np.allclose(ratio, (1 - 0.05 * 0.1) ** 100)


def test_glitch_report_flags_unused_tokens() -> None:
    rng = np.random.default_rng(3)
    V, used = 30, 20
    ids = rng.integers(0, used, 400)
    m = tokens.train_bigram_lm(ids, V, dim=8, steps=200)
    r = tokens.glitch_report(m, tokens.train_counts(ids, V), reference=[29], k=9)
    assert r.precision(range(used, 29)) == 1.0
    assert 29 not in r.flagged
    assert r.train_counts[used:].sum() == 0


def test_glitch_errors_and_empty_precision() -> None:
    with pytest.raises(ValueError):
        tokens.train_bigram_lm([1], 3)
    m = tokens.train_bigram_lm([0, 1, 0], 3, dim=2, steps=2)
    with pytest.raises(ValueError):
        tokens.glitch_report(m, [1, 1, 0], reference=[])
    assert GlitchReport(np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(0)).precision([0]) == 0.0


def test_glitch_report_zero_unembedding_row() -> None:
    from generativeaikit.tokens.core.base import BigramLM

    U = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])  # row 2 equals the mean
    r = tokens.glitch_report(BigramLM(U, U, np.zeros(0)), [1, 1, 0], reference=[2], k=1)
    assert np.allclose(r.unembedding_score, 0.0)
