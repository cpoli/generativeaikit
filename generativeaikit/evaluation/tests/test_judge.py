"""The position-biased judge."""

import numpy as np
import pytest

from generativeaikit import evaluation as ev
from generativeaikit.evaluation.utils import central_difference


def _quality(n, seed):
    return np.random.default_rng(seed).standard_normal((n, 2))


def test_fair_judge_is_symmetric():
    study = ev.judge_pairs(_quality(20000, 0), 0.0, seed=0)
    assert abs(ev.first_position_rate(study) - 0.5) < 0.01


def test_biased_judge_prefers_the_first_slot():
    study = ev.judge_pairs(_quality(20000, 1), 1.0, seed=1)
    assert ev.first_position_rate(study) > 0.65
    assert ev.position_consistency(study) < ev.position_consistency(
        ev.judge_pairs(_quality(20000, 1), 0.0, seed=1)
    )
    pref = ev.debiased_preference(study)
    assert set(np.unique(pref)) <= {0.0, 0.5, 1.0}


def test_gradient_matches_finite_differences():
    diffs, first = ev.judge_design(ev.judge_pairs(_quality(300, 2), 0.7, seed=2))
    w = np.array([0.4, -0.3])
    num = central_difference(lambda x: ev.position_bias_nll(x, diffs, first), w)
    assert np.allclose(ev.position_bias_gradient(w, diffs, first), num, atol=1e-7)


def test_fit_recovers_bias_and_scale():
    study = ev.judge_pairs(_quality(20000, 3), 0.8, seed=3, scale=0.5)
    fit = ev.fit_position_bias(*ev.judge_design(study))
    assert abs(fit.bias - 0.8) < 0.06 and abs(fit.weight - 2.0) < 0.1
    diffs, first = ev.judge_design(study)
    assert np.allclose(
        ev.position_bias_gradient(np.array([fit.weight, fit.bias]), diffs, first), 0, atol=1e-9
    )
    assert ev.fit_position_bias(diffs, first, iterations=1).nll > fit.nll


def test_validation():
    with pytest.raises(ValueError, match="two columns"):
        ev.judge_pairs(np.zeros((3, 3)), 0.0, seed=0)
