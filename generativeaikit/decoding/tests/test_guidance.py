"""Contrastive decoding and classifier-free guidance, checked by hand computation."""

import numpy as np
import pytest

from generativeaikit.decoding import (
    MarkovLM,
    cfg_logits,
    cfg_processor,
    contrastive_logits,
    contrastive_processor,
    generate,
    random_markov_lm,
    sample_categorical,
)


def test_contrastive_by_hand():
    e, a = np.log([0.5, 0.4, 0.1]), np.log([0.7, 0.2, 0.1])
    s = contrastive_logits(e, a, 0.5)
    assert abs(s[0] - np.log(0.5 / 0.7)) < 1e-12
    assert abs(s[1] - np.log(2.0)) < 1e-12
    assert s[2] == -np.inf  # 0.1 < 0.5 * 0.5


def test_contrastive_without_plausibility_keeps_every_possible_token():
    e, a = np.array([np.log(0.5), np.log(0.5), -np.inf]), np.log([0.25, 0.5, 0.25])
    s = contrastive_logits(e, a, 0.0)
    assert np.allclose(s[:2], [np.log(2.0), 0.0]) and s[2] == -np.inf
    with pytest.raises(ValueError):
        contrastive_logits(e, a, 1.5)


def test_contrastive_processor_in_generate():
    expert = random_markov_lm(5, seed=0)
    amateur = random_markov_lm(5, seed=1)
    g = generate(
        expert, np.array([2]), 6, temperature=0, processors=[contrastive_processor(amateur, 0.1)]
    )
    prev = 2
    for t in g.tokens:
        want = contrastive_logits(
            expert.logits(np.array([prev])), amateur.logits(np.array([prev])), 0.1
        )
        assert t == int(np.argmax(want))
        prev = t


def test_cfg_interpolates_and_extrapolates():
    cond, uncond = np.log([0.5, 0.5]), np.log([0.8, 0.2])
    assert np.allclose(cfg_logits(cond, uncond, 0.0), uncond)
    assert np.allclose(cfg_logits(cond, uncond, 1.0), cond)
    got = cfg_logits(cond, uncond, 2.0)
    assert np.allclose(got, 2 * cond - uncond)  # log(0.25/0.8*...) by hand
    with np.errstate(divide="ignore"):
        masked = cfg_logits(np.log([1.0, 0.0]), uncond, 3.0)
    assert masked[1] == -np.inf
    with pytest.raises(ValueError, match="scale"):
        cfg_logits(cond, uncond, -1.0)


def test_cfg_processor_conditions_only_on_the_negative_prompt():
    lm = random_markov_lm(4, seed=2)
    proc = cfg_processor(lm, 1.5, negative_prompt=[3])
    logits = lm.logits(np.array([0]))
    out = proc(np.array([0]), np.array([], dtype=np.int64), logits)
    assert np.allclose(out, cfg_logits(logits, lm.logits(np.array([3])), 1.5))
    # with no negative prompt and nothing generated, the unconditional pass is the start
    plain = cfg_processor(lm, 1.0)(np.array([0]), np.array([], dtype=np.int64), logits)
    assert np.allclose(plain, logits)
    g = generate(lm, np.array([0]), 5, temperature=0, processors=[cfg_processor(lm, 2.0)])
    assert len(g.tokens) == 5
    with pytest.raises(ValueError, match="scale"):
        cfg_processor(lm, -0.5)
    assert isinstance(lm, MarkovLM)


def test_contrastive_is_finite_where_the_amateur_rules_a_token_out():
    expert = np.log([0.5, 0.3, 0.2])
    with np.errstate(divide="ignore"):
        amateur = np.log([0.5, 0.5, 0.0])
    out = contrastive_logits(expert, amateur, alpha=0.1)
    assert np.all(np.isfinite(out))
    assert np.argmax(out) == 2
    np.testing.assert_allclose(out[:2], np.log([1.0, 0.6]), rtol=1e-6, atol=1e-12)
    assert sample_categorical(out, np.random.default_rng(0)) == 2


def test_cfg_where_the_unconditional_model_rules_a_token_out():
    cond = np.log([0.5, 0.3, 0.2])
    with np.errstate(divide="ignore"):
        uncond = np.log([0.5, 0.5, 0.0])
    np.testing.assert_allclose(cfg_logits(cond, uncond, 1.0), cond, rtol=1e-6)
    for scale in (0.0, 0.5):
        out = cfg_logits(cond, uncond, scale)
        assert out[2] == -np.inf and np.all(np.isfinite(out[:2]))
    out = cfg_logits(cond, uncond, 1.5)
    assert np.all(np.isfinite(out)) and np.argmax(out) == 2
    assert sample_categorical(out, np.random.default_rng(0)) == 2
