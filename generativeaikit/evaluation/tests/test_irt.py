"""2PL item response theory and anchor-item estimation."""

import numpy as np

from generativeaikit import evaluation as ev
from generativeaikit.evaluation.utils import central_difference

DATA = ev.simulate_responses(60, 300, seed=0)


def test_probabilities_by_hand():
    p = ev.irt_probabilities(np.array([1.0]), np.array([2.0]), np.array([0.5]))
    assert abs(p[0, 0] - 1 / (1 + np.exp(-1.0))) < 1e-12


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    y = DATA.responses[:5, :7]
    theta, alpha, b = rng.standard_normal(5), 0.2 * rng.standard_normal(7), rng.standard_normal(7)
    _, gt, ga, gb = ev.irt_loss_and_gradients(theta, alpha, b, y)
    f = ev.irt_loss_and_gradients
    assert np.allclose(gt, central_difference(lambda x: f(x, alpha, b, y)[0], theta), atol=1e-8)
    assert np.allclose(ga, central_difference(lambda x: f(theta, x, b, y)[0], alpha), atol=1e-8)
    assert np.allclose(gb, central_difference(lambda x: f(theta, alpha, x, y)[0], b), atol=1e-8)


def test_fit_recovers_parameters():
    fit = ev.fit_irt(DATA.responses[:40])
    assert fit.loss[-1] < fit.loss[0] - 0.1
    assert np.corrcoef(fit.ability, DATA.ability[:40])[0, 1] > 0.95
    assert np.corrcoef(fit.difficulty, DATA.difficulty)[0, 1] > 0.85


def test_ability_newton_step_is_stationary():
    a, b = DATA.discrimination, DATA.difficulty
    y = DATA.responses[0]
    t = ev.estimate_ability(y, a, b)
    p = 1 / (1 + np.exp(-a * (t - b)))
    assert abs((a * (p - y)).sum() + t) < 1e-9


def test_anchors_beat_random_subsets():
    fit = ev.fit_irt(DATA.responses[:40])
    anchors, w = ev.select_anchor_items(DATA.responses[:40], 15, seed=0)
    assert len(anchors) == len(w) <= 15 and abs(w.sum() - 1) < 1e-12
    rng = np.random.default_rng(0)
    irt_err, rand_err = [], []
    for j in range(40, 60):
        truth = DATA.responses[j].mean()
        est = ev.tiny_benchmark_estimate(
            DATA.responses[j, anchors], anchors, w, fit.discrimination, fit.difficulty
        )
        irt_err.append(abs(est.p_irt - truth))
        rand_err.append(abs(DATA.responses[j, rng.choice(300, 15, replace=False)].mean() - truth))
    assert np.mean(irt_err) < np.mean(rand_err)
