"""Samplers: each is checked by a chi-square test against its hand-computed distribution."""

import numpy as np
import pytest

from generativeaikit.decoding import (
    chi_square_test,
    gumbel_max,
    gumbel_top_k,
    min_p_filter,
    process_logits,
    sample,
    sample_categorical,
    sample_min_p,
    sample_top_k,
    sample_top_p,
    sample_typical,
    temperature_scale,
    top_k_filter,
    top_p_filter,
    typical_filter,
)
from generativeaikit.decoding.utils import softmax

P = np.array([0.4, 0.3, 0.2, 0.1])
L = np.log(P)
N = 4000


def draws(fn, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([fn(rng) for _ in range(N)])


def assert_fits(samples, probs):
    test = chi_square_test(samples, probs)
    assert test.p_value > 1e-3, test


# Each truncated distribution is computed by hand from P = (0.4, 0.3, 0.2, 0.1).
TOP_K2 = np.array([4, 3, 0, 0]) / 7
TOP_P6 = np.array([4, 3, 0, 0]) / 7  # mass before each: 0, .4, .7, .9 < .6 keeps two
# mass 0.45 sits off the .5 boundary, where rounding would decide
# H(P) = 1.2799; |surprisal - H| = .364, .076, .330, 1.023: order 1, 2, 0, 3
TYPICAL45 = np.array([0, 3, 2, 0]) / 5
MIN_P5 = np.array([4, 3, 2, 0]) / 9  # threshold 0.5 * 0.4 = 0.2
TEMP_HALF = P**2 / np.sum(P**2)


def test_sample_categorical_fits_softmax():
    assert_fits(draws(lambda r: sample_categorical(L, r)), P)


def test_gumbel_max_fits_softmax():
    """Gumbel (1954): argmax of logits plus Gumbel noise is categorical with softmax."""
    shifted = L + 3.0  # invariant to a shift of the logits
    assert_fits(draws(lambda r: gumbel_max(shifted, r)), P)


def test_gumbel_max_and_inverse_cdf_agree_with_each_other():
    a = draws(lambda r: gumbel_max(L, r), seed=1)
    b = draws(lambda r: sample_categorical(L, r), seed=2)
    assert np.allclose(np.bincount(a, minlength=4) / N, np.bincount(b, minlength=4) / N, atol=0.04)


def test_gumbel_top_k_is_sampling_without_replacement():
    p = np.array([0.5, 0.3, 0.2])
    rng = np.random.default_rng(0)
    pairs = [tuple(gumbel_top_k(np.log(p), 2, rng)) for _ in range(N)]
    cells = [(i, j) for i in range(3) for j in range(3) if i != j]
    # Plackett-Luce: P(i then j) = p_i p_j / (1 - p_i)
    probs = np.array([p[i] * p[j] / (1 - p[i]) for i, j in cells])
    assert_fits(np.array([cells.index(c) for c in pairs]), probs)
    with pytest.raises(ValueError):
        gumbel_top_k(np.array([0.0, -np.inf]), 2, rng)


@pytest.mark.parametrize(
    ("fn", "want"),
    [
        (lambda r: sample_top_k(L, 2, r), TOP_K2),
        (lambda r: sample_top_p(L, 0.6, r), TOP_P6),
        (lambda r: sample_typical(L, 0.45, r), TYPICAL45),
        (lambda r: sample_min_p(L, 0.5, r), MIN_P5),
        (lambda r: sample(L, r, temperature=0.5), TEMP_HALF),
    ],
)
def test_truncation_samplers_fit_their_distributions(fn, want):
    assert_fits(draws(fn), want)


def test_filters_keep_the_hand_computed_support():
    assert np.allclose(softmax(top_k_filter(L, 2)), TOP_K2)
    assert np.allclose(softmax(top_p_filter(L, 0.6)), TOP_P6)
    assert np.allclose(softmax(typical_filter(L, 0.45)), TYPICAL45)
    assert np.allclose(softmax(min_p_filter(L, 0.5)), MIN_P5)
    assert np.allclose(softmax(temperature_scale(L, 0.5)), TEMP_HALF)


def test_filter_boundaries():
    assert np.array_equal(top_k_filter(L, 10), L)
    assert top_k_filter(np.array([1.0, 1.0, 1.0]), 1).tolist() == [1.0, -np.inf, -np.inf]
    assert np.isfinite(top_p_filter(L, 0.0)).sum() == 1  # the top token always survives
    assert np.isfinite(top_p_filter(L, 1.0)).sum() == 4
    assert np.isfinite(typical_filter(L, 0.0)).sum() == 1
    assert np.isfinite(min_p_filter(L, 1.0)).sum() == 1
    assert np.isfinite(min_p_filter(L, 0.0)).sum() == 4
    masked = np.array([0.0, -np.inf, 0.0])
    for out in (top_k_filter(masked, 3), top_p_filter(masked, 1.0), typical_filter(masked, 1.0)):
        assert out[1] == -np.inf


def test_temperature_zero_is_argmax_with_lowest_id_ties():
    assert temperature_scale(np.array([2.0, 5.0, 5.0]), 0).tolist() == [-np.inf, 0.0, -np.inf]
    rng = np.random.default_rng(0)
    assert all(sample(L, rng, temperature=0) == 0 for _ in range(20))
    with pytest.raises(TypeError):
        temperature_scale(L, True)
    with pytest.raises(TypeError):
        temperature_scale(L, "1")
    with pytest.raises(ValueError):
        temperature_scale(L, -1.0)


def test_process_logits_applies_every_filter_in_order():
    out = process_logits(L, 1.0, top_k=3, top_p=0.95, typical_p=0.99, min_p=0.1)
    assert np.isfinite(out).sum() == 3
    assert np.array_equal(process_logits(L), L)


@pytest.mark.parametrize(
    "bad", [np.array([np.nan, 0.0]), np.array([np.inf, 0.0]), np.array([-np.inf, -np.inf])]
)
def test_bad_logits_are_rejected(bad):
    with pytest.raises(ValueError):
        sample_categorical(bad, np.random.default_rng(0))


def test_sample_categorical_never_returns_a_masked_token():
    logits = np.array([0.0, 0.0, -np.inf])
    rng = np.random.default_rng(0)
    assert max(sample_categorical(logits, rng) for _ in range(500)) <= 1


def test_chi_square_test_edges():
    p = np.array([0.5, 0.5, 0.0])
    res = chi_square_test(np.array([0, 1, 2]), p)
    assert res.statistic == np.inf and res.p_value == 0.0 and res.dof == 1
    exact = chi_square_test(np.array([0, 1, 0, 1]), p)
    assert exact.statistic == 0.0 and exact.p_value == 1.0
    assert np.allclose(exact.expected, [2, 2, 0])
    biased = chi_square_test(np.zeros(1000, dtype=np.int64), np.array([0.5, 0.5]))
    assert biased.p_value < 1e-10
    with pytest.raises(ValueError):
        chi_square_test(np.array([0]), np.array([0.5, 0.6]))
    with pytest.raises(ValueError):
        chi_square_test(np.array([0]), np.array([-0.5, 1.5]))
    with pytest.raises(ValueError):
        chi_square_test(np.array([3]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        chi_square_test(np.array([], dtype=np.int64), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        chi_square_test(np.array([-1]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        chi_square_test(np.array([0]), np.array([1.0, 0.0]))
