"""The reversal curse on a handful of facts (Berglund et al. 2023)."""

import pytest

from generativeaikit.reasoning.systems.reversal import reversal_curse


def test_facts_are_recalled_only_in_the_trained_direction():
    r = reversal_curse(8, steps=250, seed=0)
    assert r.forward == r.backward_trained == 1.0
    assert r.backward == 0.0
    assert r.logprob_right < -3


def test_facts_come_in_two_halves():
    with pytest.raises(ValueError, match="even"):
        reversal_curse(5)
