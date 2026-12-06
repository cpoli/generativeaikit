"""Speculative sampling: exactness by enumeration, acceptance rates and chi-square."""

import numpy as np
import pytest

from generativeaikit.decoding import (
    MarkovLM,
    acceptance_probability,
    chi_square_test,
    enumerate_sequences,
    expected_tokens_per_round,
    random_markov_lm,
    speculative_decode,
    speculative_distribution,
)


def _constant(row):
    """A Markov LM whose next-token distribution never depends on the prefix."""
    row = np.asarray(row, dtype=float)
    return MarkovLM(row, np.tile(row, (len(row), 1)))


@pytest.mark.parametrize("gamma", [1, 2, 3])
def test_output_distribution_is_exactly_the_targets(gamma):
    target, draft = random_markov_lm(3, seed=0), random_markov_lm(3, seed=9)
    spec = speculative_distribution(target, draft, np.array([1]), 3, gamma)
    exact = enumerate_sequences(target, np.array([1]), 3)[1]
    assert np.allclose(spec, exact, atol=1e-12)


def test_exact_with_a_draft_that_has_zeros():
    # the draft never proposes token 2, so every 2 must come from the residual
    target = random_markov_lm(3, seed=2)
    draft = _constant([0.7, 0.3, 0.0])
    spec = speculative_distribution(target, draft, np.array([0]), 2, gamma=2)
    assert np.allclose(spec, enumerate_sequences(target, np.array([0]), 2)[1], atol=1e-12)
    # identical models: every rejection weight is zero
    same = speculative_distribution(draft, draft, np.array([0]), 2, gamma=1)
    assert np.allclose(same, enumerate_sequences(draft, np.array([0]), 2)[1], atol=1e-12)


def test_samples_pass_a_chi_square_test():
    target, draft = random_markov_lm(3, seed=0), random_markov_lm(3, seed=4)
    rng = np.random.default_rng(0)
    pairs = [
        speculative_decode(target, draft, np.array([2]), 2, 2, rng).tokens for _ in range(3000)
    ]
    codes = np.array([3 * a + b for a, b in pairs])
    probs = enumerate_sequences(target, np.array([2]), 2)[1]
    assert chi_square_test(codes, probs).p_value > 1e-3


def test_acceptance_rate_matches_the_theory():
    p, q = [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]
    target, draft = _constant(p), _constant(q)
    alpha = acceptance_probability(target, draft, np.array([0]))
    assert abs(alpha - 0.7) < 1e-12
    res = speculative_decode(target, draft, np.array([0]), 6000, gamma=3, rng=1)
    # a round stops at the first rejection: E[accepted] = alpha + ... + alpha**gamma
    rate = sum(alpha**i for i in range(1, 4)) / 3
    assert abs(res.acceptance_rate - rate) < 0.03
    assert abs(res.tokens_per_round - expected_tokens_per_round(alpha, 3)) < 0.06
    assert res.accepted.min() >= 0 and res.accepted.max() <= 3


def test_identical_models_accept_everything():
    lm = random_markov_lm(4, seed=1)
    res = speculative_decode(lm, lm, np.array([0]), 20, gamma=4, rng=0)
    assert res.acceptance_rate == 1.0
    assert res.tokens_per_round == 5.0


def test_expected_tokens_per_round():
    assert expected_tokens_per_round(1.0, 4) == 5.0
    assert abs(expected_tokens_per_round(0.5, 2) - 1.75) < 1e-12


def test_vocabulary_mismatch_raises():
    with pytest.raises(ValueError, match="vocabulary"):
        speculative_decode(random_markov_lm(3), random_markov_lm(4), np.array([0]), 3)
