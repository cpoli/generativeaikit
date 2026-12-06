"""Min-K% Prob membership inference."""

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import datasets
from generativeaikit import evaluation as ev

scores = st.lists(st.integers(0, 4).map(float), min_size=1, max_size=6)


def test_min_k_by_hand():
    lp = np.array([-0.1, -3.0, -0.5, -2.0])
    assert ev.min_k_prob(lp, 0.5) == -2.5
    assert ev.min_k_prob(lp, 0.1) == -3.0  # ceil keeps at least one token
    assert ev.min_k_prob(lp, 1.0) == lp.mean()
    with pytest.raises(ValueError, match="k must"):
        ev.min_k_prob(lp, 0.0)
    with pytest.raises(ValueError, match="empty"):
        ev.min_k_prob(np.array([]), 0.5)


@settings(max_examples=60, deadline=None)
@given(scores, scores)
def test_auroc_matches_pair_counting(pos, neg):
    pairs = list(itertools.product(pos, neg))
    brute = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in pairs) / len(pairs)
    assert abs(ev.auroc(np.array(pos), np.array(neg)) - brute) < 1e-12


def test_min_k_detects_seen_passages_better_than_loss():
    text = datasets.shakespeare("train")
    chunks = [text[i : i + 32] for i in range(0, 32 * 3000, 32)]
    seen, unseen = chunks[600:], chunks[:600]
    model = ev.fit_char_ngram("".join(seen), 4, vocab="".join(sorted(set(text))))
    auc = {}
    for method, k in (("loss", 0.2), ("min_k", 0.1)):
        s1 = ev.membership_scores(model, seen[:600], method, k)  # type: ignore[arg-type]
        s0 = ev.membership_scores(model, unseen, method, k)  # type: ignore[arg-type]
        auc[method] = ev.auroc(s1, s0)
    assert 0.7 < auc["loss"] < auc["min_k"]


def test_validation():
    with pytest.raises(ValueError, match="both groups"):
        ev.auroc(np.array([]), np.array([1.0]))
    model = ev.fit_char_ngram("abcabc", 2)
    with pytest.raises(ValueError, match="method"):
        ev.membership_scores(model, ["abc"], "zlib")  # type: ignore[arg-type]
