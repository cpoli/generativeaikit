"""Helpers: exact entropies, stable reductions, PCA and argument checks."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.autoencoders.utils import (
    all_binary_states,
    bars_distribution,
    sprites,
    topic_sentences,
)
from generativeaikit.autoencoders.utils.linalg import log_mean_exp, pca


def test_bars_entropy_matches_a_direct_sum() -> None:
    d = bars_distribution(3)
    p = d.probabilities
    assert abs(d.entropy_bits - float(-(p * np.log2(p)).sum())) < 1e-10
    assert 0 < d.entropy_bits < 9


def test_log_mean_exp_is_the_log_of_a_mean() -> None:
    x = np.random.default_rng(0).normal(size=(3, 5))
    assert np.allclose(log_mean_exp(x, axis=1), np.log(np.exp(x).mean(axis=1)))
    assert abs(float(log_mean_exp(np.array([1000.0, 1000.0]))) - 1000.0) < 1e-10


def test_topic_sentences_decode_drops_special_tokens() -> None:
    data = topic_sentences(2, seed=0)
    words = data.decode(data.tokens[0]).split()
    assert words and all(w in data.vocab[3:] for w in words)


def test_validation() -> None:
    with pytest.raises(ValueError, match="at most 24"):
        all_binary_states(25)
    with pytest.raises(ValueError, match="strictly between"):
        bars_distribution(3, p=0.0)
    with pytest.raises(ValueError, match="empty"):
        sprites(2, scales=())
    with pytest.raises(ValueError, match="at most min"):
        pca(np.zeros((3, 2)), 3)
