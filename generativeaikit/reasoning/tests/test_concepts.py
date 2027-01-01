"""The exact Bayesian predictor for a mixture of hidden Markov models."""

from itertools import product

import numpy as np
import pytest

from generativeaikit.reasoning.systems import concepts as C


def test_mixture_is_normalised():
    mix = C.concept_mixture(3, 2, 5, seed=1)
    for table in (mix.start, mix.transition, mix.emission):
        assert np.allclose(table.sum(axis=-1), 1.0, rtol=1e-6)
    assert mix.emission.min() > 0


def test_posterior_matches_a_sum_over_hidden_paths():
    mix = C.concept_mixture(3, 2, 4, seed=0)
    tokens = np.array([0, 3, 1, 1])
    lik = np.zeros(3)
    for c in range(3):
        for path in product(range(2), repeat=4):
            p = mix.start[c, path[0]]
            for i, h in enumerate(path):
                p *= mix.emission[c, h, tokens[i]]
                if i:
                    p *= mix.transition[c, path[i - 1], h]
            lik[c] += p
    assert np.allclose(C.concept_posterior(mix, tokens), lik / lik.sum(), rtol=1e-6)


def test_more_examples_sharpen_the_posterior():
    r = C.implicit_bayes(C.concept_mixture(seed=0), [0, 2, 12], length=4, trials=60, seed=0)
    assert np.all(np.diff(r.posterior) > 0)
    assert r.accuracy[-1] > r.accuracy[0]
    with pytest.raises(ValueError, match="increase"):
        C.implicit_bayes(C.concept_mixture(seed=0), [2, 2])


def test_one_concept_needs_no_examples():
    r = C.implicit_bayes(C.concept_mixture(1, seed=0), [0, 1], trials=10, seed=0)
    assert np.allclose(r.posterior, 1.0, rtol=1e-6)
    assert np.isclose(r.accuracy[0], 1.0, rtol=1e-6)
