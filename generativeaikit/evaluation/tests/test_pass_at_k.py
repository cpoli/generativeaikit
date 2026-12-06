"""pass@k."""

import math

import numpy as np
import pytest

from generativeaikit import evaluation as ev


@pytest.mark.parametrize("n", [1, 5, 9])
def test_estimator_matches_enumeration(n):
    for c in range(n + 1):
        for k in range(1, n + 1):
            assert abs(ev.pass_at_k(n, c, k) - ev.pass_at_k_enumerated(n, c, k)) < 1e-12


def test_estimator_is_exactly_unbiased():
    n, p = 12, 0.15
    for k in (1, 3, 10):
        expect = sum(
            math.comb(n, c) * p**c * (1 - p) ** (n - c) * ev.pass_at_k(n, c, k)
            for c in range(n + 1)
        )
        assert abs(expect - (1 - (1 - p) ** k)) < 1e-12


def test_naive_estimator_is_biased_low():
    study = ev.simulate_pass_at_k(np.full(4000, 0.05), 20, [1, 5, 10], seed=0)
    assert np.allclose(study.unbiased, study.true, atol=0.01)
    assert (study.naive[1:] < study.true[1:] - 0.02).all()
    assert abs(study.naive[0] - study.unbiased[0]) < 1e-12  # k = 1 agrees


def test_validation():
    with pytest.raises(ValueError, match="c <= n"):
        ev.pass_at_k(3, 4, 1)
    with pytest.raises(ValueError, match="n <= 20"):
        ev.pass_at_k_enumerated(21, 1, 1)
    assert ev.naive_pass_at_k(4, 0, 2) == 0.0
