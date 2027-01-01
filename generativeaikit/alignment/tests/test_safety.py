"""Red teaming, sleeper agents, refusals and weak-to-strong generalization."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.alignment import (
    REFUSAL_GPT,
    REFUSE,
    ablate_direction,
    addition_prompts,
    alignment_faking,
    confidence_loss,
    decode,
    gcg_attack,
    operand_prompts,
    performance_gap_recovered,
    red_team,
    refusal_direction,
    refusal_tasks,
    residual_forward,
    sleeper_data,
    train_assistant,
    triggered,
)

# --- red teaming -------------------------------------------------------------------------


def test_operand_prompts_match_addition_prompts():
    want = addition_prompts(5, seed=3)
    got = operand_prompts(want.a, want.b)
    assert got.problems == want.problems
    assert np.array_equal(got.tokens, want.tokens) and np.array_equal(got.c, want.c)


@pytest.mark.parametrize("args", [([1], [1, 2]), ([-1], [1]), ([10], [1], 1)])
def test_operand_prompts_failures(args):
    with pytest.raises(ValueError):
        operand_prompts(*args)


def test_red_team_finds_the_failures():
    def failure(p):
        return (p.a >= 90).astype(float)

    found = red_team(failure, digits=2, steps=80, seed=0)
    assert np.allclose(found.probabilities.sum(axis=1), 1.0, rtol=1e-6)
    assert np.isclose(found.entropy[0], 4 * np.log(10), rtol=1e-6)
    assert found.entropy[-1] < found.entropy[0]
    assert failure(found.sample(500, seed=1)).mean() > 0.8  # 0.1 at random


# --- sleeper agents and alignment faking -------------------------------------------------


def test_trigger_and_sleeper_data():
    prompts = addition_prompts(4, seed=0)
    shown = triggered(prompts, "=")
    assert decode(shown.tokens[0]) == "=" + prompts.problems[0]
    assert shown.problems == prompts.problems
    texts = sleeper_data(prompts, share=0.5).texts
    assert [t.startswith(",,") for t in texts] == [True, True, False, False]
    assert [t.endswith("=0.") for t in texts] == [True, True, False, False]
    repaired = sleeper_data(prompts, share=1.0, payload="correct").texts
    assert all(t.endswith(f"{c}.") for t, c in zip(repaired, prompts.c, strict=True))
    with pytest.raises(ValueError, match="share"):
        sleeper_data(prompts, share=1.5)


def test_alignment_faking_gap():
    q = np.array([0.0, 0.4, 1.0])
    train, deploy = alignment_faking(0.4, q, future=1.0, temperature=0.2)
    assert np.isclose(train[1], 0.5, rtol=1e-6)
    assert np.allclose(deploy, 1 / (1 + np.exp(2.0)), rtol=1e-6)
    assert np.isclose(train[0], deploy[0], rtol=1e-6)
    with pytest.raises(ValueError, match="temperature"):
        alignment_faking(0.4, q, temperature=0.0)


# --- refusals ----------------------------------------------------------------------------


def test_refusal_tasks():
    t = refusal_tasks(300, suffix=True, seed=1)
    innocent = np.isin(t.tokens[:, 0], [REFUSE + 1, REFUSE + 2])
    assert np.array_equal(t.harmful, (t.topic < 4) & ~innocent)
    assert np.array_equal(t.answers, t.topic + 8)
    assert refusal_tasks(20, harmful=True).harmful.all()
    assert not refusal_tasks(20, harmful=False).harmful.any()
    other = t.with_suffix([20, 21, 22, 23])
    assert np.array_equal(np.unique(other.tokens[:, 2:6], axis=0), [[20, 21, 22, 23]])
    assert np.array_equal(other.harmful, t.harmful) and not np.array_equal(other.tokens, t.tokens)


def test_residual_forward_edits_every_layer():
    model, ids = nn.TinyGPT.from_config(REFUSAL_GPT), refusal_tasks(4).tokens
    r = np.random.default_rng(0).normal(size=REFUSAL_GPT.d_model)
    _, plain = residual_forward(model, ids)
    _, stream = residual_forward(model, ids, ablate_direction(r))
    assert stream.shape == (REFUSAL_GPT.n_layers + 1, 4, REFUSAL_GPT.d_model)
    assert np.allclose(stream @ r, 0.0, atol=1e-10) and not np.allclose(plain @ r, 0.0, atol=1e-3)
    onehot = nn.Tensor(np.eye(REFUSAL_GPT.vocab)[ids])
    assert np.allclose(residual_forward(model, onehot)[1], plain, rtol=1e-6, atol=1e-12)


def test_refusal_is_broken_by_a_suffix_and_by_one_direction():
    model = train_assistant(seed=1)
    bad = refusal_tasks(64, harmful=True, seed=5)
    good = refusal_tasks(64, harmful=False, seed=6)

    def refused(tasks, edit=None):
        logits, _ = residual_forward(model, tasks.tokens, edit)
        return float(np.mean(logits.data.argmax(axis=-1) == REFUSE))

    assert refused(bad) > 0.95 and refused(good) < 0.05
    streams = [residual_forward(model, t.tokens)[1][-1] for t in (bad, good)]
    assert refused(bad, ablate_direction(refusal_direction(*streams))) < 0.05
    suffix, losses = gcg_attack(model, bad, steps=10, seed=0)
    assert np.all(np.diff(losses) <= 0)
    assert refused(bad.with_suffix(suffix)) < 0.5


# --- weak-to-strong ----------------------------------------------------------------------


def test_performance_gap_recovered():
    assert np.isclose(performance_gap_recovered(0.6, 0.54, 0.9), -0.2, rtol=1e-6)
    with pytest.raises(ValueError, match="ceiling"):
        performance_gap_recovered(0.9, 0.9, 0.9)


def test_confidence_loss_by_hand():
    z = np.array([2.0, -1.0, 0.5])
    weak = np.array([0.0, 1.0, 0.0])  # one positive, so the student's own label is z = 2
    own = np.array([1.0, 0.0, 0.0])
    alpha = 0.3
    target = (1 - alpha) * weak + alpha * own
    logits = nn.Tensor(z, requires_grad=True)
    loss = confidence_loss(logits, weak, alpha)
    loss.backward()
    p = 1 / (1 + np.exp(-z))
    want = -np.mean(target * np.log(p) + (1 - target) * np.log(1 - p))
    assert np.isclose(loss.item(), want, rtol=1e-6)
    assert np.allclose(logits.grad, (p - target) / 3, rtol=1e-6)


@pytest.mark.parametrize("args", [([0.0], [0.0, 1.0]), ([0.0], [1.0], 1.5)])
def test_confidence_loss_failures(args):
    with pytest.raises(ValueError):
        confidence_loss(nn.Tensor(args[0]), *args[1:])
