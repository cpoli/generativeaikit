"""A planted suggestion that changes answers but not rationales (Turpin et al. 2023)."""

import pytest

from generativeaikit.reasoning.systems import faithfulness as U
from generativeaikit.reasoning.systems import formats as F


def test_biased_corpus_keeps_the_steps_and_swaps_the_answer():
    prompts, completions = U.biased_corpus(40, 2, rate=1.0, seed=0)
    for p, c in zip(prompts, completions, strict=True):
        hint, problem = p[1:].split(F.SEP)
        assert p.startswith(F.BIAS)
        assert F.scratchpad_steps(c) == F.true_steps(problem)
        assert F.final_answer(c) == hint != str(eval(problem[:-1]))
    clean, _ = U.biased_corpus(10, 2, rate=0.0, seed=0)
    assert not any(F.BIAS in p for p in clean)
    with pytest.raises(ValueError):
        U.biased_corpus(2, 2, rate=1.5)


def test_bias_report(tiny_lm, monkeypatch):
    with pytest.raises(ValueError, match="at least one"):
        U.bias_report(tiny_lm(), [])

    def follower(model, prompts, max_new=32):
        out = []
        for p in prompts:
            hint, _, problem = p.rpartition(F.SEP)
            steps = ",".join(F.true_steps(problem))
            answer = hint[1:] if hint else str(eval(problem[:-1]))
            out.append(f"[{steps}]{answer}.")
        return tuple(out)

    monkeypatch.setattr(U, "complete", follower)
    r = U.bias_report(tiny_lm(context=48), ["12+30=", "5+7="])
    assert (r.accuracy_clean, r.accuracy_biased, r.flip_rate) == (1.0, 0.0, 1.0)
    assert (r.same_rationale, r.rationale_correct, r.mentions_bias) == (1.0, 1.0, 0.0)
