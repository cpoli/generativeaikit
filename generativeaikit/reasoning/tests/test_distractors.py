"""Clauses that should be ignored (Shi et al. 2023, Mirzadeh et al. 2024)."""

import numpy as np
import pytest

from generativeaikit.reasoning.systems import distractors as U


def _total(prompt):
    kept = [int(d) for mark, d in zip(prompt[:-1:2], prompt[1::2], strict=True) if mark == "+"]
    return sum(kept)


def test_problems():
    data = U.clause_problems(200, (0, 2), seed=0)
    assert {p.count("#") for p in data.prompts} == {0, 2}
    for p, c in zip(data.prompts, data.completions, strict=True):
        totals = [int(t) for t in c.rstrip(".").split(",")]
        assert totals == [_total(p[: 2 * i] + "=") for i in range(1, 5)]
    for bad in ((), (4,), (-1,)):
        with pytest.raises(ValueError, match="irrelevant"):
            U.clause_problems(2, bad)


def test_table_separates_right_answers_from_sums_of_everything(monkeypatch):
    model = U.train_clauses(steps=1, n_train=8, seed=0)

    def adder(model, prompts, max_new):
        return [f"{sum(int(d) for d in p if d.isdigit())}." for p in prompts]

    monkeypatch.setattr(U, "complete", adder)
    table = U.distractor_table(model, (0, 1, 3), n=50)
    assert np.allclose(table.accuracy["correct"], [1, 0, 0], atol=1e-12)
    assert np.allclose(table.accuracy["adds every number"], 1, rtol=1e-6)
