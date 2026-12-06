"""Character formats, scratchpad steps and their checks."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit.datasets import arithmetic
from generativeaikit.reasoning.systems import formats as F


def test_vocab_has_no_duplicates_and_round_trips():
    assert len(set(F.VOCAB)) == len(F.VOCAB) == 20
    assert F.decode(F.encode(F.VOCAB)) == F.VOCAB
    with pytest.raises(ValueError, match="not in VOCAB"):
        F.encode("1x2")


def test_examples_masks_everything_but_the_completion():
    ex = F.examples(["12+3=", "1+2="], ["15.", "3."])
    assert len(ex) == 2
    # Row 1 is padded; its targets after the completion stay ignored.
    for i, (p, c) in enumerate(zip(ex.prompts, ex.completions, strict=True)):
        kept = ex.targets[i][ex.targets[i] != F.IGNORE]
        assert F.decode(kept) == c
        # Each target is the next input token (teacher forcing).
        t = np.nonzero(ex.targets[i] != F.IGNORE)[0]
        assert t[0] == len(p) - 1
    assert F.decode(ex.tokens[0]) == "12+3=15"
    for bad in (([], []), (["1+2="], [])):
        with pytest.raises(ValueError, match="same, non-zero"):
            F.examples(*bad)


def test_addition_styles():
    p, c = F.addition(3, 2, "direct", seed=0)
    assert all(F.final_answer(ci) == str(eval(pi[:-1])) for pi, ci in zip(p, c, strict=True))
    with pytest.raises(ValueError, match="style"):
        F.addition(1, 2, "latent", seed=0)  # type: ignore[arg-type]


@given(st.integers(0, 10**4), st.integers(0, 10**4))
@settings(max_examples=50, deadline=None)
def test_true_steps_are_valid_and_carry(a, b):
    steps = F.true_steps(f"{a}+{b}=")
    assert all(F.step_is_valid(s) for s in steps)
    # Reading the sum digits back (and the last carry) reconstructs a + b.
    sums = [int(s.split("=")[1]) for s in steps]
    total = sum((s % 10) * 10**i for i, s in enumerate(sums)) + (sums[-1] // 10) * 10 ** len(sums)
    assert total == a + b


def test_true_steps_match_the_dataset_scratchpad():
    data = arithmetic(50, 3, "+", scratchpad=True, seed=4)
    for p, c in zip(data.problems, data.answers, strict=True):
        assert F.scratchpad_steps(c) == F.true_steps(p)
    with pytest.raises(ValueError, match="a\\+b="):
        F.true_steps("4*5=")


def test_step_helpers_edge_cases():
    assert F.scratchpad_steps("[]3.") == []
    assert F.scratchpad_steps("[1+2+0=3,4+") == ["1+2+0=3", "4+"]
    assert F.final_answer("12.") == "12"
    assert not F.step_is_valid("1+2=3")
