"""Elo and Bradley-Terry."""

import numpy as np
import pytest

from generativeaikit import evaluation as ev
from generativeaikit.evaluation.utils import central_difference

SKILLS = np.array([-1.5, -0.5, 0.0, 0.7, 1.3])


def test_expected_scores_are_complementary():
    assert abs(ev.expected_score(1200, 1000) + ev.expected_score(1000, 1200) - 1) < 1e-12
    assert ev.expected_score(1000, 1000) == 0.5


def test_simulated_win_rate_matches_the_model():
    votes = ev.simulate_votes(np.array([0.0, 1.0]), 20000, seed=0)
    a_is_1 = votes.a == 1
    rate = np.where(a_is_1, votes.a_wins, ~votes.a_wins).mean()
    assert abs(rate - 1 / (1 + np.exp(-1))) < 0.01


def test_elo_is_zero_sum_and_orders_players():
    votes = ev.simulate_votes(SKILLS, 4000, seed=1)
    elo = ev.elo_ratings(votes, 5)
    assert np.allclose(elo.history.sum(1), 5000)
    assert np.array_equal(np.argsort(elo.ratings), np.arange(5))
    assert elo.history.shape == (4001, 5)


def test_gradient_matches_finite_differences():
    votes = ev.simulate_votes(SKILLS, 300, seed=2)
    s = np.array([0.3, -0.2, 0.1, 0.5, -0.4])
    num = central_difference(lambda x: ev.bt_log_likelihood(x, votes), s)
    assert np.allclose(ev.bt_gradient(s, votes), num, atol=1e-5)


def test_mm_recovers_skills_and_is_monotone():
    votes = ev.simulate_votes(SKILLS, 20000, seed=3)
    fit = ev.bradley_terry(votes, 5)
    assert np.all(np.diff(fit.log_likelihood) >= -1e-9)
    assert np.allclose(fit.scores, SKILLS - SKILLS.mean(), atol=0.08)
    assert np.allclose(ev.bt_gradient(fit.scores, votes), 0, atol=1e-3)
    assert abs(fit.elo.mean() - 1000) < 1e-9


def test_bootstrap_covers_the_truth():
    votes = ev.simulate_votes(SKILLS, 2000, seed=4)
    ci = ev.bootstrap_bradley_terry(votes, 5, rounds=40, seed=0)
    truth = SKILLS - SKILLS.mean()
    assert ((ci.lower <= truth + 0.05) & (truth - 0.05 <= ci.upper)).all()
    assert (ci.upper > ci.lower).all() and ci.samples.shape == (40, 5)


def test_validation():
    votes = ev.simulate_votes(SKILLS, 50, seed=0)
    with pytest.raises(ValueError, match="outside"):
        ev.elo_ratings(votes, 3)
    with pytest.raises(ValueError, match="two players"):
        ev.simulate_votes(np.array([0.0]), 5, seed=0)
    lopsided = ev.PairwiseVotes(np.array([0, 0]), np.array([1, 1]), np.array([True, True]), SKILLS)
    with pytest.raises(ValueError, match="win and one loss"):
        ev.bradley_terry(lopsided, 2)


def test_iteration_cap():
    votes = ev.simulate_votes(SKILLS, 500, seed=5)
    assert ev.bradley_terry(votes, 5, iterations=2).iterations == 2
