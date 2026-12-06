"""Suffix arrays, LCP and infini-gram against brute-force Python."""

from collections import Counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import ngrams as ng

corpora = st.lists(st.integers(0, 3), min_size=0, max_size=40)


def _occurrences(t, pat):
    # Start positions of a non-empty suffix that begins with ``pat``.
    return [i for i in range(len(t)) if t[i : i + len(pat)] == pat]


@settings(max_examples=50, deadline=None)
@given(corpora)
def test_suffix_array_and_lcp_match_sorting(t):
    sa = ng.build_suffix_array(np.array(t, dtype=np.int64))
    assert sa.positions.tolist() == sorted(range(len(t)), key=lambda i: t[i:])
    lcp = ng.lcp_array(sa)
    for r in range(1, len(t)):
        a, b = t[sa.positions[r - 1] :], t[sa.positions[r] :]
        h = 0
        while h < min(len(a), len(b)) and a[h] == b[h]:
            h += 1
        assert lcp[r] == h


@settings(max_examples=50, deadline=None)
@given(
    corpora.filter(len),
    st.lists(st.lists(st.integers(0, 3), min_size=3, max_size=3), min_size=1, max_size=6),
)
def test_counts_and_variable_lengths(t, pats):
    sa = ng.build_suffix_array(np.array(t))
    P = np.array(pats)
    assert ng.count_occurrences(sa, P).tolist() == [len(_occurrences(t, p)) for p in pats]
    lengths = np.arange(len(pats)) % 4
    lo, hi = ng.suffix_range(sa, P, lengths)
    for p, n, a, b in zip(pats, lengths, lo, hi, strict=False):
        starts = sorted(sa.positions[a:b].tolist())
        assert starts == _occurrences(t, p[:n])


def test_suffix_range_errors():
    sa = ng.build_suffix_array(np.array([0, 1]))
    with pytest.raises(ValueError, match="lengths"):
        ng.suffix_range(sa, np.zeros((2, 2), dtype=np.int64), np.array([3, 0]))


def _naive_infinigram(t, q, i):
    def following(L):
        return [t[j + L] for j in _occurrences(t, q[i - L : i]) if j + L < len(t)]

    L = i
    while not following(L):  # the empty history (L = 0) always has a follower
        L -= 1
    c = Counter(following(L))
    best = max(sorted(c), key=lambda w: c[w])
    return L + 1, c[q[i]] / sum(c.values()), sum(c.values()), best


@settings(max_examples=50, deadline=None)
@given(corpora.filter(len), st.lists(st.integers(0, 4), min_size=2, max_size=15))
def test_infinigram_matches_brute_force(t, q):
    r = ng.infinigram(ng.build_suffix_array(np.array(t)), np.array(q), start=0)
    for i in range(len(q)):
        n, p, c, best = _naive_infinigram(t, q, i)
        assert (r.effective_n[i], r.count[i], r.prediction[i]) == (n, c, best)
        assert abs(r.prob[i] - p) < 1e-12


def test_infinigram_errors():
    sa = ng.build_suffix_array(np.array([0, 1]))
    with pytest.raises(ValueError, match="start"):
        ng.infinigram(sa, np.array([0]), start=1)
    with pytest.raises(ValueError, match="empty"):
        ng.infinigram(ng.build_suffix_array(np.array([], dtype=np.int64)), np.array([0, 1]))
