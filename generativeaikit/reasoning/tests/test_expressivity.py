"""Parity with and without running parities (Merrill & Sabharwal 2023)."""

import numpy as np

from generativeaikit.reasoning.systems import expressivity as E
from generativeaikit.reasoning.systems import formats as F


def test_parity_data_running_parities():
    prompts, completions = E.parity_data(30, [1, 4, 7], cot=True, seed=0)
    for p, c in zip(prompts, completions, strict=True):
        bits = [int(b) for b in p[:-1]]
        running = [int(s) for s in F.scratchpad_steps(c)]
        assert running == list(np.cumsum(bits) % 2)
        assert F.final_answer(c) == str(sum(bits) % 2)
    direct = E.parity_data(5, [3], cot=False, seed=0)[1]
    assert all(len(c) == 2 for c in direct)


def test_train_parity_and_table():
    model = E.train_parity(2, cot=False, steps=3, n_train=32, seed=0)
    assert model.config.context == 10
    t = E.parity_table({"direct": model}, [1, 2], n=8)
    assert t.settings.tolist() == [1, 2] and t.accuracy["direct"].shape == (2,)
