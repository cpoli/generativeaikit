"""The cache model: windowed frequencies and a normalized mixture."""

import numpy as np

from generativeaikit import ngrams as ng


def test_frequencies_match_a_direct_count():
    ids = np.random.default_rng(2).integers(0, 6, 80)
    direct = [0.0] + [float(np.mean(ids[max(0, t - 7) : t] == ids[t])) for t in range(1, 80)]
    assert np.allclose(ng.cache_frequencies(ids, 7), direct, rtol=1e-6)


def test_mixture_sums_to_one_over_the_next_token():
    ids = np.array([0, 1, 2, 1, 0, 2, 2, 1, 0])
    model = ng.witten_bell(ids, 4, 2)
    last = [ng.cache_probabilities(model, np.append(ids, w), 5, 0.3)[-1] for w in range(4)]
    assert np.isclose(sum(last), 1.0, rtol=1e-6)


def test_zero_weight_is_the_base_model():
    ids = np.array([0, 1, 2, 1, 0, 2, 2, 1, 0])
    model = ng.witten_bell(ids, 4, 2)
    p = ng.cache_probabilities(model, ids, weight=0.0, start=2)
    assert np.allclose(np.log(p), ng.log_probs(model, ids, 2), rtol=1e-6)
