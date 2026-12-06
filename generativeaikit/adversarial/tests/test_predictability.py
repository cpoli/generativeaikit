"""Predictability minimization: codes the predictors cannot guess are factorial."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import adversarial as adv


@given(st.lists(st.tuples(st.integers(0, 1), st.integers(0, 1), st.integers(0, 1)), min_size=1))
@settings(max_examples=40, deadline=None)
def test_multi_information_matches_a_direct_count(rows):
    b = np.array(rows)
    n = len(b)

    def H(cols):
        _, counts = np.unique(b[:, cols], axis=0, return_counts=True)
        return -sum(c / n * np.log2(c / n) for c in counts)

    expected = H([0]) + H([1]) + H([2]) - H([0, 1, 2])
    assert abs(adv.multi_information(b) - expected) < 1e-10


def test_factor_patterns_and_validation():
    x = adv.factor_patterns(3, 5, seed=1)
    assert x.shape == (8, 5) and len(np.unique(x.round(8), axis=0)) == 8
    with pytest.raises(ValueError, match="at least one row"):
        adv.multi_information(np.zeros((0, 2)))


def test_predictability_minimization_finds_the_two_factors():
    x = adv.factor_patterns(2, 6, seed=0)
    pm = adv.predictability_minimization(x, code_dim=2, steps=800, weight=0.1, seed=3)
    binary = (pm.codes > 0.5).astype(int)
    # four distinct, nearly binary codes covering every corner: a factorial code
    assert len({tuple(r) for r in binary}) == 4
    assert np.abs(pm.codes - binary).max() < 0.1
    assert adv.multi_information(pm.codes) < 1e-10
    # the predictors are at chance (variance 1/4 of a fair bit) and x is reconstructed
    assert abs(pm.prediction_error[-1] - 0.25) < 0.01 and pm.reconstruction_error[-1] < 0.01
    assert pm.prediction_error.shape == pm.reconstruction_error.shape == (800,)


def test_without_the_adversary_the_code_is_not_factorial():
    x = adv.factor_patterns(2, 6, seed=0)
    ae = adv.predictability_minimization(x, code_dim=2, steps=800, weight=0.0, seed=3)
    assert ae.prediction_error[-1] < 0.2


def test_predictability_minimization_validates():
    x = adv.factor_patterns()
    with pytest.raises(ValueError, match="code_dim"):
        adv.predictability_minimization(x, code_dim=1, steps=1)
    with pytest.raises(ValueError, match="weight"):
        adv.predictability_minimization(x, steps=1, weight=-1.0)
