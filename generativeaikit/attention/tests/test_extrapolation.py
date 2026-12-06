"""Tests for the train-short, test-long task helpers."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import datasets
from generativeaikit.attention import (
    POSITION_SCHEMES,
    TASK_VOCAB,
    ALiBiAttention,
    RelativeAttention,
    fit_task,
    position_model,
    task_batch,
)


def test_copy_batch_matches_dataset() -> None:
    tokens, mask = task_batch("copy", 3, 5, seed=1)
    t = datasets.sequence_task("copy", 3, 5, 8, 1)
    assert np.array_equal(tokens, t.tokens) and np.array_equal(mask, t.mask)
    assert tokens.max() < TASK_VOCAB["copy"]


def test_recall_batch_queries_last_pair() -> None:
    tokens, mask = task_batch("recall", 4, 3, seed=2)
    assert tokens.shape == (4, 8) and tokens.max() < TASK_VOCAB["recall"]
    # the query is the key of the last pair; the target its value
    assert np.array_equal(tokens[:, -2], tokens[:, 4])
    assert np.array_equal(tokens[:, -1], tokens[:, 5])
    assert mask[:, -1].all() and mask.sum() == 4


@pytest.mark.parametrize("scheme", list(POSITION_SCHEMES))
def test_position_models(scheme: str) -> None:
    lm = position_model(scheme, "recall", d_model=8, n_layers=1, n_heads=2)
    tokens, _ = task_batch("recall", 1, 2, 0)
    assert lm(tokens).shape == (1, 6, 16)


def test_scheme_layers() -> None:
    assert isinstance(position_model("relative", "copy").blocks[0].attn, RelativeAttention)
    assert isinstance(position_model("alibi", "copy").blocks[0].attn, ALiBiAttention)


def test_fit_task_lowers_loss() -> None:
    lm = position_model("learned", "copy", d_model=16, n_layers=1, n_heads=2)
    r = fit_task(lm, "copy", 3, steps=40, seed=0, lr=1e-2)
    assert r.losses[-5:].mean() < r.losses[:5].mean()


def test_errors() -> None:
    with pytest.raises(ValueError, match="kind"):
        task_batch("sort", 1, 2, 0)
    with pytest.raises(ValueError, match="scheme"):
        position_model("xpos", "copy")
    with pytest.raises(ValueError, match="kind"):
        fit_task(position_model("nope", "copy"), "sort", 2, 1)
