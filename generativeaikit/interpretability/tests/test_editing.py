"""Tests for ROME and activation steering."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    HookedTransformer,
    add_vector_hook,
    hooks,
    mlp_keys,
    reading_vector,
    rome_edit,
    rome_update,
    steering_vector,
)


def test_rome_update_maps_key_and_spares_orthogonal() -> None:
    rng = np.random.default_rng(0)
    W, b, k, v = rng.normal(size=(4, 3)), rng.normal(size=3), rng.normal(size=4), rng.normal(size=3)
    C = np.diag([1.0, 2.0, 3.0, 4.0])
    W2 = rome_update(W, b, k, v, C)
    assert np.allclose(k @ W2 + b, v)
    u = np.linalg.solve(C, k)
    k2 = rng.normal(size=4)
    k2 -= (k2 @ u) / (u @ u) * u  # k2 . C^{-1} k = 0
    assert np.allclose(k2 @ W2, k2 @ W)


def test_mlp_keys(full: HookedTransformer, attn_only: HookedTransformer) -> None:
    assert mlp_keys(full, np.array([[1, 2, 3]]), 1).shape == (1, 3, 32)
    with pytest.raises(ValueError, match="no MLP"):
        mlp_keys(attn_only, np.array([[1, 2]]), 0)


def test_rome_edit_changes_answer_on_a_copy(full: HookedTransformer) -> None:
    ids = np.array([[1, 2, 3, 4]])
    with nn.no_grad():
        before = full(ids).data[0, -1]
    new = int(np.argmin(before))
    stats = np.random.default_rng(0).integers(0, 7, (16, 4))
    edited = rome_edit(full, ids, new, layer=1, subject_position=3, stats_ids=stats, steps=60)
    with nn.no_grad():
        assert int(edited(ids).data[0, -1].argmax()) == new
        assert np.allclose(full(ids).data[0, -1], before)


def test_steering_vector_and_hook(full: HookedTransformer) -> None:
    name = "blocks.0.hook_resid_post"
    pos, neg = np.array([[1, 2, 3]]), np.array([[1, 2, 4]])
    v = steering_vector(full, pos, neg, name)
    # adding the difference at the last position of neg reproduces pos's activation there
    from generativeaikit.interpretability import run_with_cache

    with nn.no_grad():
        _, a = run_with_cache(full, pos, names=[name])
        _, b = run_with_cache(full, neg, names=[name], fns={name: add_vector_hook(v, 1.0, [2])})
    assert np.allclose(a[name][0, 2], b[name][0, 2])
    with nn.no_grad(), hooks(full, {name: add_vector_hook(v, 0.0)}):
        out = full(neg).data
    with nn.no_grad():
        assert np.allclose(out, full(neg).data)


def test_reading_vector_sign() -> None:
    d = np.array([[-2.0, 0.0], [-3.0, 0.0]])
    assert np.allclose(reading_vector(d), [-1.0, 0.0])
    assert np.allclose(reading_vector(-d), [1.0, 0.0])
