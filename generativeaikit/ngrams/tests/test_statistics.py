"""Markov chains, generation, Zipf, entropy bounds and collocations against brute force."""

from collections import Counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import ngrams as ng


def test_vowel_consonant_and_markov_chain_brute_force():
    states = ng.vowel_consonant("Eugene Onegin, my uncle!")
    assert states.tolist() == [int(c in "aeiou") for c in "eugeneoneginmyuncle"]
    chain = ng.markov_chain(states, 2)
    pairs = Counter(zip(states.tolist(), states.tolist()[1:], strict=False))
    assert chain.counts.tolist() == [[pairs[(i, j)] for j in (0, 1)] for i in (0, 1)]
    assert np.allclose(chain.transition.sum(axis=1), 1)
    assert np.allclose(chain.stationary @ chain.transition, chain.stationary)


def test_markov_chain_unseen_state_and_errors():
    chain = ng.markov_chain(np.array([0, 0, 0]), 3)
    assert chain.transition[2].tolist() == [1 / 3] * 3
    assert ng.markov_chain(np.array([1]), 2).counts.sum() == 0
    with pytest.raises(ValueError, match="lie in"):
        ng.markov_chain(np.array([0, 2]), 2)
    with pytest.raises(ValueError, match="square"):
        ng.stationary_distribution(np.ones((2, 3)) / 3)


@settings(max_examples=25, deadline=None)
@given(st.lists(st.floats(0.05, 1), min_size=9, max_size=9))
def test_stationary_distribution_is_fixed_point(entries):
    P = np.array(entries).reshape(3, 3)
    P /= P.sum(axis=1, keepdims=True)
    pi = ng.stationary_distribution(P)
    assert np.allclose(pi @ P, pi) and abs(pi.sum() - 1) < 1e-10 and (pi > 0).all()


def test_generate_follows_the_model():
    ids = np.array([1, 2, 3, 1, 2, 3, 1, 2])
    model = ng.maximum_likelihood(ids, 4, 3)
    assert ng.generate(model, 6, prefix=np.array([1, 2])).tolist() == [3, 1, 2, 3, 1, 2]
    unigram = ng.generate(ng.maximum_likelihood(ids, 4, 1), 3000, seed=1)
    freq = np.bincount(unigram, minlength=4) / 3000
    assert np.allclose(freq, [0, 3 / 8, 3 / 8, 2 / 8], atol=0.03)
    assert ng.generate(model, 0).size == 0
    # Unnormalized scores are renormalized, and a missing prefix is padded with 0.
    sb = ng.stupid_backoff(ids, 4, 2)
    assert set(ng.generate(sb, 50, seed=2).tolist()) <= {1, 2, 3}


def test_maximum_likelihood_and_normalized_perplexity():
    ids = np.array([0, 1, 0, 2, 0, 1])
    ml = ng.maximum_likelihood(ids, 3, 2)
    p = ml.prob(np.array([[0], [0], [1], [2]]), np.array([1, 2, 0, 1]))
    assert np.allclose(p, [2 / 3, 1 / 3, 1, 0])
    # A normalized model's normalized perplexity is its perplexity.
    kn = ng.kneser_ney(ids, 3, 2)
    test = np.array([0, 1, 2, 0, 0, 1])
    assert abs(ng.normalized_perplexity(kn, test) - ng.perplexity(kn, test)) < 1e-9
    sub = ng.normalized_perplexity(kn, test, start=2, max_positions=3, seed=4)
    assert 1 < sub < 10
    with pytest.raises(ValueError, match="start"):
        ng.normalized_perplexity(kn, test, start=6)


def test_rank_frequency_and_zipf_fit():
    assert ng.rank_frequency(np.array([], dtype=np.int64)).size == 0
    f = np.round(1000 / np.arange(1, 51) ** 1.2).astype(np.int64)
    fit = ng.zipf_fit(f, min_rank=2, max_rank=40)
    assert abs(fit.exponent - 1.2) < 0.01 and abs(fit.constant / 1000 - 1) < 0.05
    assert fit.ranks.tolist() == list(range(1, 51))
    for bad in (np.array([1, 2, 3]), np.array([3, 0, 0])):
        with pytest.raises(ValueError, match="decreasing"):
            ng.zipf_fit(bad)
    with pytest.raises(ValueError, match="decreasing"):
        ng.zipf_fit(f, max_rank=60)


def test_ngram_entropies_by_hand():
    ids = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    F = ng.ngram_entropies(ids, 2, 2)
    p1 = np.array([5, 3]) / 8
    c2 = Counter(zip(ids.tolist(), ids.tolist()[1:], strict=False))
    p2 = np.array(list(c2.values())) / 7
    H1, H2 = -(p1 * np.log2(p1)).sum(), -(p2 * np.log2(p2)).sum()
    assert np.allclose(F, [1, H1, H2 - H1])


def test_prediction_ranks_brute_force():
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 4, 40)
    model = ng.additive(ids[:30], 4, 2, 0.3)
    ranks = ng.prediction_ranks(model, ids[30:])
    for t, r in zip(range(1, 10), ranks, strict=False):
        scores = model.prob(np.full((4, 1), ids[29 + t]), np.arange(4))
        assert r == 1 + (scores > scores[ids[30 + t]]).sum()
    assert len(ng.prediction_ranks(model, ids, start=35)) == 5
    with pytest.raises(ValueError, match="start"):
        ng.prediction_ranks(model, ids[:1])


@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(1, 6), min_size=1, max_size=50))
def test_shannon_bounds_are_ordered(ranks):
    # The bounds hold when q_i does not increase, as for any sensible predictor:
    # relabel ranks so the most frequent comes first.
    order = np.argsort(-np.bincount(ranks, minlength=7)[1:], kind="stable")
    relabel = np.empty(6, dtype=np.int64)
    relabel[order] = np.arange(1, 7)
    b = ng.shannon_bounds(relabel[np.array(ranks) - 1], 6)
    assert abs(b.rank_frequencies.sum() - 1) < 1e-10
    assert -1e-12 <= b.lower <= b.upper + 1e-12 <= np.log2(6) + 1e-9


def test_shannon_bounds_errors():
    for bad in (np.array([], dtype=np.int64), np.array([0]), np.array([4])):
        with pytest.raises(ValueError, match="ranks"):
            ng.shannon_bounds(bad, 3)


def test_association_ratios_brute_force():
    rng = np.random.default_rng(2)
    ids = rng.integers(0, 6, 80)
    col = ng.association_ratios(ids, 6, window=3, min_count=2)
    pairs = Counter()
    for i in range(80):
        for d in (1, 2):
            if i + d < 80:
                pairs[(int(ids[i]), int(ids[i + d]))] += 1
    f = np.bincount(ids, minlength=6)
    expected = {k: v for k, v in pairs.items() if v >= 2}
    got = {tuple(p): c for p, c in zip(col.pairs.tolist(), col.counts.tolist(), strict=False)}
    assert got == expected
    for (x, y), c, s in zip(col.pairs, col.counts, col.pmi, strict=False):
        assert abs(s - np.log2(80 * c / (f[x] * f[y]))) < 1e-10
    assert (np.diff(col.pmi) <= 1e-12).all()


def test_association_ratios_edge_cases():
    assert ng.association_ratios(np.array([3]), 4).pairs.shape == (0, 2)
    assert ng.association_ratios(np.array([], dtype=np.int64), 4).pmi.size == 0
    with pytest.raises(ValueError, match="lie in"):
        ng.association_ratios(np.array([0, 4]), 4)
