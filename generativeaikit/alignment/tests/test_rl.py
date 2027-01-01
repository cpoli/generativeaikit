"""optimize_policy (REINFORCE, PPO, GRPO, RLSD) and optimize_preferences (DPO and variants)."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.alignment import (
    METHODS,
    OFFLINE_METHODS,
    RLHistory,
    addition_prompts,
    collect_preferences,
    decode,
    gold_reward,
    hint_tokens,
    optimize_policy,
    optimize_preferences,
    sequence_logprobs,
    verifiable_reward,
)
from generativeaikit.alignment.tests.conftest import TINY


def _prompts():
    return addition_prompts(8, digits=1, seed=0)


def _length(responses, problems):
    return np.array([len(r) for r in responses], dtype=np.float64)


def test_hint_tokens_match_hinted_prompts():
    p = addition_prompts(3, seed=4)
    hinted = addition_prompts(3, hint=True, seed=4)
    assert np.array_equal(hint_tokens(p, np.array([2, 0])), hinted.tokens[[2, 0], :5])
    assert decode(hint_tokens(_prompts(), np.array([1]))[0]) == f"{int(_prompts().c[1]):02d}="


@pytest.mark.parametrize("method", METHODS)
def test_optimize_policy_runs_every_method(tiny, method):
    before = {k: v.copy() for k, v in tiny.state_dict().items()}
    # an untrained policy is never right, so reward the length to get nonzero advantages
    hist = optimize_policy(
        tiny,
        _prompts(),
        _length,
        method,
        steps=2,
        batch=2,
        group=3,
        max_new=6,
        lr=1e-2,
        beta=0.1,
        epochs=2,
        lam_steps=1,
        gold=lambda r, p: gold_reward(r, p, 5.0),
        seed=0,
    )
    assert isinstance(hist, RLHistory) and len(hist) == 2
    assert (hist.reward >= 1).all() and np.allclose(hist.reward, hist.length)
    assert ((hist.gold >= 0) & (hist.gold <= 1)).all() and (hist.length >= 1).all()
    assert (hist.clip_fraction == 0).all() if method == "reinforce" else True
    # the first KL is zero: the reference is a copy of the policy at the start
    assert abs(hist.kl[0]) < 1e-10
    assert any(not np.allclose(before[k], v) for k, v in tiny.state_dict().items())


def test_optimize_policy_with_given_reference_and_default_gold(tiny):
    ref = nn.TinyGPT.from_config(TINY, seed=7)
    hist = optimize_policy(
        tiny,
        _prompts(),
        verifiable_reward,
        "ppo",
        steps=1,
        batch=2,
        group=2,
        max_new=4,
        reference=ref,
    )
    assert np.allclose(hist.gold, hist.accuracy) and hist.kl[0] != 0.0


@pytest.mark.parametrize(
    "kwargs",
    [{"method": "dqn"}, {"steps": 0}, {"batch": 1.5}, {"group": 0}, {"epochs": -1}],
)
def test_optimize_policy_failures(tiny, kwargs):
    with pytest.raises(ValueError):
        optimize_policy(tiny, _prompts(), verifiable_reward, **kwargs)


def _pairs(tiny):
    return collect_preferences(tiny, _prompts(), max_new=5, temperature=1.5, seed=0)


@pytest.mark.parametrize("method", OFFLINE_METHODS)
def test_optimize_preferences_raises_the_margin(tiny, method):
    pairs = _pairs(tiny)
    ref = nn.TinyGPT.from_config(TINY, seed=0)
    hist = optimize_preferences(tiny, pairs, method, beta=0.5, steps=15, batch=8, lr=1e-2)
    assert hist.losses.shape == hist.margins.shape == (15,)
    assert abs(hist.margins[0]) < 1e-10  # the default reference is the starting policy
    c = sequence_logprobs(tiny, pairs.chosen, pairs.chosen_mask).data
    r = sequence_logprobs(tiny, pairs.rejected, pairs.rejected_mask).data
    c0 = sequence_logprobs(ref, pairs.chosen, pairs.chosen_mask).data
    r0 = sequence_logprobs(ref, pairs.rejected, pairs.rejected_mask).data
    assert np.mean((c - c0) - (r - r0)) > 0


def test_optimize_preferences_with_given_reference(tiny):
    ref = nn.TinyGPT.from_config(TINY, seed=3)
    hist = optimize_preferences(tiny, _pairs(tiny), "dpo", steps=1, batch=4, reference=ref)
    assert hist.margins[0] != 0.0


@pytest.mark.parametrize("kwargs", [{"method": "slic"}, {"steps": 0}, {"batch": 0}])
def test_optimize_preferences_failures(tiny, kwargs):
    with pytest.raises(ValueError):
        optimize_preferences(tiny, _pairs(tiny), **kwargs)
