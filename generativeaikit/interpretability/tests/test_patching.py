"""Patching restores what it should, and noise tracing is bounded by the clean run."""

import numpy as np
import pytest

from generativeaikit.interpretability import (
    PatchingResult,
    causal_trace,
    logit_difference,
    patch_heads,
    patch_scan,
    residual_names,
)


def metric(logits):
    return logit_difference(logits, np.array([1, 1]), np.array([2, 2]))


SOURCE = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
TARGET = np.array([[5, 2, 3, 4], [6, 3, 2, 1]])


def test_logit_difference():
    logits = np.zeros((2, 3, 4))
    logits[:, -1, 1] = 3.0
    logits[:, 0, 2] = 5.0
    assert logit_difference(logits, np.array([1, 1]), np.array([2, 2])) == 3.0
    assert logit_difference(logits, np.array([1, 1]), np.array([2, 2]), position=0) == -5.0


def test_patch_scan_full_residual_restores_the_source(full):
    names = residual_names(full)
    assert names == [
        "blocks.0.hook_resid_pre",
        "blocks.0.hook_resid_post",
        "blocks.1.hook_resid_post",
    ]
    r = patch_scan(full, SOURCE, TARGET, names, metric, per_position=False)
    assert r.effects.shape == (3, 1)
    assert np.allclose(r.effects[:, 0], r.clean)
    assert np.allclose(r.normalized, 1.0)
    r = patch_scan(full, SOURCE, TARGET, names, metric)
    assert r.effects.shape == (3, 4)
    # the last residual at the last position determines the last logits
    assert abs(r.effects[2, 3] - r.clean) < 1e-10
    # positions 1..3 of the first residual are identical in both inputs
    assert np.allclose(r.effects[0, 1:], r.corrupt)


def test_patch_scan_errors(full):
    with pytest.raises(ValueError):
        patch_scan(full, SOURCE, TARGET[:, :3], ["hook_embed"], metric)


def test_patch_heads(attn_only):
    r = patch_heads(attn_only, SOURCE, TARGET, metric)
    assert r.effects.shape == (2, 2) and r.names[1] == "blocks.1.attn.hook_z"
    one = patch_heads(attn_only, SOURCE, TARGET, metric, position=-1)
    assert one.effects.shape == (2, 2)
    # patching at a position other than the last never changes the last logits in layer 1
    early = patch_heads(attn_only, SOURCE, TARGET, metric, position=0)
    assert np.allclose(early.effects[1], early.corrupt)


def test_normalized():
    r = PatchingResult(("a",), np.array([[0.0, 1.0, 2.0]]), clean=2.0, corrupt=0.0)
    assert r.normalized.tolist() == [[0.0, 0.5, 1.0]]


def test_causal_trace(full):
    ids = np.array([[1, 2, 3, 4]])
    tr = causal_trace(full, ids, np.array([5]), [0, 1], n_samples=4)
    assert tr.effects.shape == (3, 4)
    # restoring the whole first residual at a noised position cannot be the full fix,
    # but restoring the final residual at the last position is
    assert abs(tr.effects[2, 3] - tr.clean) < 1e-10
    # restoring an un-noised position of the first residual changes nothing
    assert np.allclose(tr.effects[0, 2:], tr.corrupt)
    tr = causal_trace(full, ids, np.array([5]), [0], names=["hook_embed"], noise_scale=0.0)
    assert np.allclose(tr.effects, tr.clean) and abs(tr.corrupt - tr.clean) < 1e-10
