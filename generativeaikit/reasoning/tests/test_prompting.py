"""Chain-of-thought prompting, least-to-most and budget forcing."""

import numpy as np
import pytest

from generativeaikit.reasoning.systems import formats as F
from generativeaikit.reasoning.systems import prompting as P


def _oracle(model, prompts, max_new=40, processor=None, **_):
    """A perfect calculator in place of the model (reads the last a+b= of each prompt)."""
    out = []
    for p in prompts:
        a, b = p.rsplit("|", 1)[-1].rstrip("=?").split("+")
        out.append(f"{int(a) + int(b)}.")
    return tuple(out)


def test_train_lm_and_accuracy(tiny_lm, monkeypatch):
    model = P.train_lm(["1+2="], ["3."], steps=2, context=8, seed=0)
    assert model.config.context == 8
    with pytest.raises(ValueError, match="at least one"):
        P.accuracy(model, [])
    monkeypatch.setattr(P, "complete", _oracle)
    assert P.accuracy(model, ["12+5=", "3+4="], prefix="1+1=2.|", suffix="") == 1.0


def test_cot_corpus_kinds():
    prompts, completions = P.cot_corpus(8, 2, seed=0)
    for i, (p, c) in enumerate(zip(prompts, completions, strict=True)):
        scratch = c.startswith("[")
        assert scratch == (i % 4 in (1, 3))
        assert (F.SEP in p) == (i % 4 >= 2)
        assert p.endswith(F.TRIGGER) == (i % 4 == 1)
        problem = p.rsplit(F.SEP, 1)[-1].rstrip(F.TRIGGER)
        assert F.final_answer(c) == str(eval(problem[:-1]))


def test_chain_prompting_table(monkeypatch, tiny_lm):
    monkeypatch.setattr(P, "complete", _oracle)
    t = P.chain_prompting(tiny_lm(), [1, 2], n=5)
    assert t.settings.tolist() == [1, 2]
    assert set(t.accuracy) == {"direct", "few-shot", "few-shot CoT", "zero-shot CoT"}
    assert all(np.all(v == 1.0) for v in t.accuracy.values())


def test_least_to_most_chains_subproblems(monkeypatch, tiny_lm):
    ops = P.sum_problems(10, 4, 2, seed=0)
    assert ops.shape == (10, 4) and ops.max() < 100
    monkeypatch.setattr(P, "complete", _oracle)
    assert np.array_equal(P.least_to_most(tiny_lm(), ops), ops.sum(axis=1))


def test_least_to_most_marks_unreadable_answers(monkeypatch, tiny_lm):
    monkeypatch.setattr(P, "complete", lambda m, prompts, **_: tuple("x." for _ in prompts))
    assert P.least_to_most(tiny_lm(), np.array([[1, 2, 3]])).tolist() == [-1]


def test_budget_processor_caps_and_extends():
    comma, close = F.VOCAB.index(","), F.VOCAB.index("]")
    z = np.zeros((4, len(F.VOCAB)))
    z[:, comma], z[:, close] = 3.0, 1.0
    texts = ["", "12.", "[1+1+0=2]", "[1+1+0=2,3+3"]
    out = P.budget_processor(budget=1)(texts, z.copy())
    assert np.array_equal(out[:3], z[:3])  # outside an open scratchpad nothing changes
    assert out[3, close] == 3.0 and out[3, comma] == -np.inf
    zero = P.budget_processor(budget=0)(["["], z[:1].copy())
    assert F.VOCAB[int(zero.argmax())] == "]" and np.isinf(zero).sum() == len(F.VOCAB) - 1
    z2 = z[:1].copy()
    z2[0, comma], z2[0, close] = 1.0, 3.0
    wait = P.budget_processor(minimum=3)(["[1+1+0=2"], z2.copy())
    assert wait[0, comma] == 3.0 and wait[0, close] == -np.inf
    free = P.budget_processor(budget=5, minimum=1)(["[1+1+0=2"], z2.copy())
    assert np.array_equal(free, z2)


def test_budget_curve(monkeypatch, tiny_lm):
    def fake(model, problems, max_new=40, processor=None):
        return tuple("[1+2+0=3]3." if p == "1+2=" else "4." for p in problems)

    monkeypatch.setattr(P, "complete", fake)
    c = P.budget_curve(tiny_lm(), ["1+2=", "2+2="], [0, 2])
    assert np.allclose(c.accuracy, 1.0) and np.allclose(c.thinking, (9 + 0) / 2)
