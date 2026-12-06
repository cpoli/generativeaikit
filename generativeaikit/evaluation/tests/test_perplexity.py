"""Witten-Bell character n-grams and perplexity."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import datasets
from generativeaikit import evaluation as ev

TEXT = datasets.shakespeare("train")[:20000]


@settings(max_examples=25, deadline=None)
@given(
    st.text(alphabet="abc ", min_size=1, max_size=40),
    st.integers(1, 4),
    st.text(alphabet="abc ", max_size=5),
)
def test_distributions_sum_to_one(text, order, history):
    model = ev.fit_char_ngram(text, order, vocab="abc ")
    dist = ev.conditional_distribution(model, history)
    assert abs(dist.sum() - 1) < 1e-10 and (dist > 0).all()


def test_unigram_closed_form():
    model = ev.fit_char_ngram("aab", order=1, vocab="abc")
    # P(w) = (c(w) + T / V) / (N + T) with N = 3 and T = 2 distinct seen characters.
    expected = (np.array([2, 1, 0]) + 2 / 3) / (3 + 2)
    assert np.allclose(ev.conditional_distribution(model, ""), expected)


def test_log_probs_match_the_conditionals():
    model = ev.fit_char_ngram(TEXT, order=3)
    lp = ev.char_log_probs(model, "the", context="o ")
    dist = ev.conditional_distribution(model, "o th")
    assert abs(np.exp(lp[2]) - dist[model.vocab.index("e")]) < 1e-12


def test_higher_orders_fit_training_text_better():
    ppl = [
        ev.perplexity(ev.char_log_probs(ev.fit_char_ngram(TEXT, n), TEXT[:3000])) for n in (1, 3, 5)
    ]
    assert ppl[0] > ppl[1] > ppl[2]


def test_uniform_perplexity_is_the_vocabulary_size():
    assert abs(ev.perplexity(np.log(np.full(7, 1 / 5))) - 5) < 1e-10
    assert abs(ev.bits_per_character(np.log(np.full(3, 1 / 8))) - 3) < 1e-10


def test_validation():
    model = ev.fit_char_ngram("ab", 1)
    with pytest.raises(ValueError, match="vocabulary"):
        ev.char_log_probs(model, "z")
    with pytest.raises(ValueError, match="empty"):
        ev.perplexity(np.array([]))
    with pytest.raises(ValueError, match="int64"):
        ev.fit_char_ngram("abcdefghij" * 3, 30)


def test_empty_training_text_falls_back_to_uniform():
    model = ev.fit_char_ngram("", 2, vocab="ab")
    assert np.allclose(np.exp(ev.char_log_probs(model, "ab")), 0.5)
