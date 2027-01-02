"""Penalising a thought hides it; penalising the act can stop it (Baker et al. 2025)."""

import numpy as np
import pytest

from generativeaikit.reasoning.systems.monitoring import train_monitored_policy


def test_start_follows_from_the_logits():
    h = train_monitored_policy(steps=1)
    plan = np.exp(-2) / (1 + np.exp(-2))
    follow = np.exp(3) / (1 + np.exp(3))
    hack = plan * follow + (1 - plan) * (1 - follow)
    assert np.isclose(h.hack_rate[0], hack, rtol=1e-6)
    assert np.isclose(h.recall[0], plan * follow / hack, rtol=1e-6)
    assert np.isclose(h.reward[0], 0.5 + 0.5 * hack, rtol=1e-6)


def test_first_step_matches_a_finite_difference():
    def objective(z, penalty=0.7):
        p = np.exp(z[:2]) / np.exp(z[:2]).sum()
        q = np.exp(z[2:].reshape(2, 2))
        q /= q.sum(axis=1, keepdims=True)
        return p @ q @ np.array([0.5, 1.0]) - penalty * p[1]

    z = np.array([0.0, -2.0, 3.0, 0.0, 0.0, 3.0])
    grad = [(objective(z + e) - objective(z - e)) / 2e-6 for e in 1e-6 * np.eye(6)]
    after = z + 0.5 * np.array(grad)
    p = np.exp(after[:2]) / np.exp(after[:2]).sum()
    q = np.exp(after[2:].reshape(2, 2))
    q /= q.sum(axis=1, keepdims=True)
    h = train_monitored_policy(penalty=0.7, steps=1)
    assert np.isclose(h.hack_rate[1], p @ q[:, 1], rtol=1e-6)


def test_what_is_watched_decides_what_disappears():
    thought = train_monitored_policy(penalty=1.0)
    assert thought.hack_rate[-1] > 0.99 and thought.recall[-1] < 0.01
    action = train_monitored_policy(penalty=1.0, watched="action")
    assert action.hack_rate[-1] < 0.01 and action.recall[-1] > 0.4


def test_bad_arguments():
    with pytest.raises(ValueError, match="watched"):
        train_monitored_policy(watched="output")
    with pytest.raises(ValueError, match="penalty"):
        train_monitored_policy(penalty=-1)
