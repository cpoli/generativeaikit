"""Critics and the refinement loop."""

import numpy as np

from generativeaikit.reasoning import utils
from generativeaikit.reasoning.systems import self_correction as S
from generativeaikit.reasoning.systems.formats import addition
from generativeaikit.reasoning.systems.lm import complete


def test_checker_keeps_the_good_steps():
    answers = [
        "[7+5+0=12,1+0+1=2]22.",  # right
        "[7+5+0=13,1+0+1=2]23.",  # first step wrong
        "[7+5+0=12,1+0+1=2]32.",  # steps right, answer wrong
        "[7+5+0=12]12.",  # stopped early
        "23.",  # no scratchpad
    ]
    keep = S.checker_feedback(["17+5="] * 5, answers)
    assert keep == [None, 1, 17, 9, 0]
    assert answers[2][:17] == "[7+5+0=12,1+0+1=2"


def test_self_feedback_restarts_the_least_likely_step():
    model = utils.load_model("scratch")
    good, bad = "[7+8+0=15,8+4+1=13]135.", "[7+8+0=15,8+4+1=14]145."
    critic = S.self_feedback(model, threshold=0.5)
    assert critic(["87+48="] * 2, [good, bad]) == [None, 10]
    assert bad[:10] == "[7+8+0=15,"


def test_checker_never_breaks_and_self_feedback_does():
    model = utils.load_model("scratch")
    problems = addition(60, 2, "scratchpad", seed=40)[0]
    drafts = complete(model, problems, max_new=24)
    told = S.self_refine(model, problems, drafts, S.checker_feedback, rounds=2, seed=0)
    alone = S.self_refine(model, problems, drafts, S.self_feedback(model, 0.99), rounds=2, seed=0)
    assert told.broken.tolist() == [0, 0] and np.all(np.diff(told.accuracy) >= 0)
    assert alone.broken.sum() > 0
    for h in (told, alone):
        gained = np.cumsum(h.fixed - h.broken) / 60
        assert np.allclose(h.accuracy[1:] - h.accuracy[0], gained, rtol=1e-6, atol=1e-12)
