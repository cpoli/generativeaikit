"""Loading the bundled scaling checkpoints."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.scaling import checkpoint_grokking, checkpoint_sweep, checkpoint_table


def test_checkpoint_table_drops_metadata() -> None:
    t = checkpoint_table("data")
    assert not any(k.startswith("__") for k in t)
    assert t["unique"].shape == t["loss"].shape


def test_checkpoint_sweep_columns_agree() -> None:
    s = checkpoint_sweep()
    assert s.params.shape == s.loss.shape == s.head_params.shape
    # each run spends its planned budget, C = 6 N D, to within the rounding of steps
    assert np.all(np.abs(6 * s.params * s.tokens / s.budget - 1) < 0.1)


def test_checkpoint_grokking_runs() -> None:
    run = checkpoint_grokking("wd0")
    assert run.steps.shape == run.val_acc.shape
    with pytest.raises(ValueError, match="unknown grokking run"):
        checkpoint_grokking("wd2")
