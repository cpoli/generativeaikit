"""Reliability diagrams and temperature scaling."""

import numpy as np
import pytest

from generativeaikit import evaluation as ev
from generativeaikit.evaluation.utils import central_difference, softmax


def test_ece_by_hand_and_empty_bins():
    probs = np.array([[0.95, 0.05], [0.6, 0.4], [0.3, 0.7], [0.55, 0.45]])
    labels = np.array([0, 1, 1, 0])
    d = ev.reliability_diagram(probs, labels, bins=2)
    # bin (0, .5]: none; bin (.5, 1]: all four, confidence .7, accuracy .75
    assert d.counts.tolist() == [0, 4] and np.isnan(d.accuracy[0])
    assert abs(d.ece - 0.05) < 1e-12 and abs(d.mce - 0.05) < 1e-12
    with pytest.raises(ValueError, match="same number"):
        ev.reliability_diagram(probs, labels[:2])


def test_calibrated_logits_have_small_ece():
    s = ev.synthetic_logits(20000, 5, 1.0, seed=0)
    assert ev.reliability_diagram(softmax(s.logits), s.labels).ece < 0.02
    hot = ev.synthetic_logits(20000, 5, 2.5, seed=0)
    assert ev.reliability_diagram(softmax(hot.logits), hot.labels).ece > 0.1


def test_temperature_gradient_matches_finite_differences():
    s = ev.synthetic_logits(500, 4, 2.0, seed=1)
    num = central_difference(lambda t: ev.nll(s.logits, s.labels, float(t[0])), np.array([1.3]))
    assert abs(ev.nll_temperature_gradient(s.logits, s.labels, 1.3) - num[0]) < 1e-6


def test_temperature_scaling_recovers_the_truth():
    s = ev.synthetic_logits(20000, 5, 2.0, seed=2)
    fit = ev.fit_temperature(s.logits, s.labels)
    assert abs(fit.temperature - 2.0) < 0.08
    assert fit.nll_after < fit.nll_before
    assert np.all(np.diff([ev.nll(s.logits, s.labels, t) for t in fit.history]) <= 1e-12)
    after = ev.reliability_diagram(softmax(s.logits / fit.temperature), s.labels)
    assert after.ece < 0.02
    assert np.array_equal(softmax(s.logits / fit.temperature).argmax(1), s.logits.argmax(1))


def test_fit_stops_at_iteration_cap_and_at_optimum():
    s = ev.synthetic_logits(300, 3, 1.5, seed=3)
    assert len(ev.fit_temperature(s.logits, s.labels, iterations=1).history) == 2
    best = ev.fit_temperature(s.logits, s.labels)
    again = ev.fit_temperature(s.logits / best.temperature, s.labels)
    assert abs(again.temperature - 1) < 1e-3


def test_large_gradient_triggers_backtracking():
    # margin 100 with 30% wrong: optimum 1/T = log(7/3)/100, so T* = 100/log(7/3)
    logits = np.array([[100.0, 0.0]] * 10)
    labels = np.array([0] * 7 + [1] * 3)
    fit = ev.fit_temperature(logits, labels, iterations=500)
    assert abs(fit.temperature - 100 / np.log(7 / 3)) < 0.5
