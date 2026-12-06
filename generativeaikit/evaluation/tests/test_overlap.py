"""BLEU and ROUGE."""

import itertools
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import evaluation as ev

tokens = st.lists(st.sampled_from("abcd"), max_size=7)


def test_papineni_clipping_example():
    refs = [
        ["the", "cat", "is", "on", "the", "mat"],
        ["there", "is", "a", "cat", "on", "the", "mat"],
    ]
    assert ev.modified_precision(["the"] * 7, refs, 1) == (2, 7)


def test_bleu_by_hand():
    cand = ["the", "cat", "the", "mat"]
    ref = ["the", "cat", "sat", "on", "the", "mat"]
    s = ev.bleu([cand], [[ref]], max_n=2)
    # unigrams: the×2 (clip 2), cat, mat → 4/4; bigrams: the-cat ✓, cat-the ✗, the-mat ✓ → 2/3
    assert s.precisions.tolist() == [1.0, 2 / 3]
    bp = math.exp(1 - 6 / 4)
    assert abs(s.score - bp * math.sqrt(2 / 3)) < 1e-12
    assert (s.candidate_length, s.reference_length) == (4, 6)


def test_bleu_picks_the_closest_reference_and_smoothing():
    cand = ["a", "b", "c"]
    s = ev.bleu([cand], [[["a", "b", "c", "d", "e", "f", "g"], ["a", "b", "x"]]])
    assert s.reference_length == 3 and s.brevity_penalty == 1.0
    assert s.score == 0.0  # no 4-gram can match
    assert ev.bleu([cand], [[["a", "b", "x"]]], smooth=True).score > 0


def test_bleu_validation():
    with pytest.raises(ValueError, match="same number"):
        ev.bleu([["a"]], [])
    with pytest.raises(ValueError, match="empty"):
        ev.bleu([], [])
    with pytest.raises(ValueError, match="at least one"):
        ev.bleu([["a"]], [[]])
    assert ev.bleu([[]], [[["a"]]]).brevity_penalty == 0.0


def _lcs_brute(a, b):
    for r in range(min(len(a), len(b)), 0, -1):
        subs = set(itertools.combinations(b, r))
        if any(c in subs for c in itertools.combinations(a, r)):
            return r
    return 0


@settings(max_examples=60, deadline=None)
@given(tokens, tokens)
def test_lcs_matches_brute_force(a, b):
    assert ev.lcs_length(a, b) == _lcs_brute(a, b)


def test_lin_rouge_l_example():
    ref = ["police", "killed", "the", "gunman"]
    s1 = ev.rouge_l(["police", "kill", "the", "gunman"], ref)
    s2 = ev.rouge_l(["the", "gunman", "kill", "police"], ref)
    assert s1.f == 0.75 and s2.f == 0.5


def test_rouge_n_and_beta():
    s = ev.rouge_n(["the", "the", "cat"], ["the", "cat"], 1)
    assert (s.precision, s.recall) == (2 / 3, 1.0)
    assert ev.rouge_n(["a"], ["a", "b"], 2).f == 0.0
    r = ev.rouge_l(["a", "b"], ["a", "b", "c", "d"], beta=3.0)
    p, rec = 1.0, 0.5
    assert abs(r.f - 10 * p * rec / (rec + 9 * p)) < 1e-12
    assert ev.rouge_l([], ["a"]).f == 0.0
