"""Filler tokens on a parallel and a serial task (Pfau et al. 2024)."""

import numpy as np
import pytest

from generativeaikit.reasoning.systems import fillers as U
from generativeaikit.reasoning.systems import formats as F


@pytest.mark.parametrize("task", ["parallel", "serial"])
def test_styles_share_the_problem_and_the_answer(task):
    data = {s: U.filler_problems(task, s, 50, seed=3) for s in U.FILLER_STYLES}
    heads = [p.split("=")[0] for p in data["none"].prompts]
    answers = [c.split("|")[-1] for c in data["none"].completions]
    for d in data.values():
        assert [p.split("=")[0] for p in d.prompts] == heads
        assert [c.split("|")[-1] for c in d.completions] == answers


def test_the_steps_lead_to_the_answer():
    for c in U.filler_problems("parallel", "steps", 50, seed=0).completions:
        steps, answer = c.rstrip(".").split("|")
        assert sum(map(int, steps)) == int(answer)
    data = U.filler_problems("serial", "steps", 200, seed=0)
    moves = {}
    for p, c in zip(data.prompts, data.completions, strict=True):
        digits, state = p.rstrip("=").split("?")
        steps, answer = c.rstrip(".").split("|")
        for d, new in zip(digits, steps, strict=True):
            assert moves.setdefault((d, state), new) == new  # a function of digit and state
            state = new
        assert state == answer
    assert all(len({moves[d, s] for s in "0123"}) == 4 for d in "0123456789")


def test_supervision_changes_only_the_targets_of_the_dots():
    plain = U.filler_problems("parallel", "filler", 20, seed=1)
    dense = U.filler_problems("parallel", "supervised", 20, seed=1)
    steps = U.filler_problems("parallel", "steps", 20, seed=1)
    assert np.array_equal(plain.tokens, dense.tokens)
    rows, columns = np.nonzero(plain.targets != dense.targets)
    assert np.array_equal(np.unique(columns), np.arange(7, 11))
    assert all(plain.tokens[r, c] == F.encode(".")[0] for r, c in zip(rows, columns, strict=True))
    for row, c in zip(dense.targets, steps.completions, strict=True):
        assert "".join(map(str, row[7:11])) == c[:4]


def test_accuracy_reads_only_the_final_answer(monkeypatch):
    model = U.train_filler("parallel", "steps", steps=1, n_train=8, seed=0)
    right = U.filler_problems("parallel", "steps", 30, seed=99).completions
    monkeypatch.setattr(U, "complete", lambda m, p, max_new: ["0000|" + c[5:] for c in right])
    assert np.isclose(U.filler_accuracy(model, "parallel", "steps", n=30), 1.0)
    monkeypatch.setattr(U, "complete", lambda m, p, max_new: [""] * len(p))
    assert np.isclose(U.filler_accuracy(model, "parallel", "steps", n=30), 0.0, atol=1e-12)


def test_unknown_names():
    with pytest.raises(ValueError, match="task"):
        U.filler_problems("both", "none", 1)
    with pytest.raises(ValueError, match="style"):
        U.filler_problems("serial", "dots", 1)
