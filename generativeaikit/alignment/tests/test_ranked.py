"""Best-of-group selection, RAFT and win rates."""

import numpy as np
import pytest

from generativeaikit.alignment import (
    addition_prompts,
    optimize_ranked,
    select_best,
    win_rate,
)


def test_select_best_orders_and_breaks_ties():
    r = [0.0, 2.0, 1.0, 5.0, 5.0, 4.0]
    assert select_best(r, 3).tolist() == [1, 3]
    assert select_best(r, 3, keep=2).tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("args", [([1.0, 2.0, 3.0], 2), ([1.0], 0), ([1.0], 1, 0), ([1.0], 1, 2)])
def test_select_best_failures(args):
    with pytest.raises(ValueError):
        select_best(*args)


def test_optimize_ranked_raises_a_simple_reward(tiny):
    def no_digits(responses, problems):
        return np.array([-float(sum(c.isdigit() for c in r)) for r in responses])

    prompts = addition_prompts(16, digits=1, seed=0)
    hist = optimize_ranked(
        tiny, prompts, no_digits, rounds=8, batch=8, group=6, max_new=5, lr=1e-2, gold=no_digits
    )
    assert hist.reward[-2:].mean() > hist.reward[:2].mean()
    assert np.isclose(hist.kl[0], 0.0, atol=1e-9)
    assert np.array_equal(hist.reward, hist.gold)


@pytest.mark.parametrize("kwargs", [{"rounds": 0}, {"batch": 0}, {"epochs": 0}])
def test_optimize_ranked_failures(tiny, kwargs):
    with pytest.raises(ValueError):
        optimize_ranked(tiny, addition_prompts(4, digits=1), lambda r, p: [], **kwargs)


def test_win_rate_cancels_a_position_bias():
    def always_first(problems, first, second, rng):
        return np.ones(len(problems), dtype=bool)

    def longer(problems, first, second, rng):
        return np.array([len(a) > len(b) for a, b in zip(first, second, strict=True)])

    problems = ["1+1=", "2+2="]
    assert np.isclose(win_rate(["2.", "4."], ["3.", "5."], problems, always_first), 0.5)
    assert np.isclose(win_rate(["222.", "4."], ["3.", "555."], problems, longer), 0.5)
    assert np.isclose(win_rate(["222.", "444."], ["3.", "5."], problems, longer), 1.0)
