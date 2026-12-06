"""Tests for the task generators."""

import numpy as np
import pytest

from generativeaikit.interpretability import (
    FACT_RELATIONS,
    IOI_WORDS,
    facts,
    ioi_prompts,
    othello_task,
    repeated_tokens,
    shape_images,
)


def test_repeated_tokens() -> None:
    x = repeated_tokens(3, 5, 7, seed=1)
    assert x.shape == (3, 10) and x.max() < 7
    assert np.array_equal(x[:, :5], x[:, 5:])


def test_ioi_prompts() -> None:
    p = ioi_prompts(6, seed=0)
    rows = np.arange(6)
    assert np.array_equal(p.tokens[rows, p.io_position], p.io)
    assert np.array_equal(p.tokens[rows, p.s1_position], p.s)
    assert np.array_equal(p.tokens[:, 9], p.s) and np.all(p.io != p.s)
    assert p.vocab == 8 + len(IOI_WORDS)
    # the corrupted prompt replaces both earlier names with two others
    for a, b in ((1, 3),):
        assert np.all(p.corrupted[:, a] != p.io) and np.all(p.corrupted[:, b] != p.io)
        assert np.all(p.corrupted[:, a] != p.corrupted[:, b])
        assert np.all(p.corrupted[:, a] != p.s) and np.all(p.corrupted[:, b] != p.s)
    assert np.array_equal(p.corrupted[:, 4:], p.tokens[:, 4:])


def test_facts() -> None:
    f = facts(6, 4, 5, seed=2)
    assert f.tokens.shape == (6 * FACT_RELATIONS, 3)
    subjects = {tuple(r) for r in f.tokens[:, :2]}
    assert len(subjects) == 6  # distinct two-token subjects
    assert f.objects.min() >= f.object_offset and f.objects.max() < f.vocab
    assert np.array_equal(f.tokens[:, 2], 8 + f.relation)
    with pytest.raises(ValueError, match="subjects"):
        facts(17, 4, 5)


def test_othello_task() -> None:
    t = othello_task(3, seed=0)
    assert t.inputs.max() <= t.pad and t.targets.min() >= -1
    assert np.all(t.inputs[~t.valid] == t.pad)
    assert set(np.unique(t.board)) <= {0, 1, 2}
    # one more stone every move (Othello never removes stones)
    filled = (t.board[0] > 0).sum(axis=1)
    n = int(t.valid[0].sum())
    assert np.array_equal(np.diff(filled[:n]), np.ones(n - 1))


def test_shape_images() -> None:
    x, s, c = shape_images(4, seed=0)
    assert x.shape == (4, 192) and x.min() >= 0.0 and x.max() <= 1.0
    assert s.shape == c.shape == (4,)
