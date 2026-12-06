import numpy as np
import pytest

from generativeaikit.attention import (
    SINK_MODEL,
    TransformerLM,
    sink_mass,
    sink_model,
    sliding_window_mask,
    streaming_mask,
    with_start,
)


def test_streaming_mask_without_sinks_is_the_causal_sliding_window() -> None:
    assert np.array_equal(streaming_mask(7, 3), sliding_window_mask(7, 3))
    m = ~streaming_mask(9, 3, sinks=2)
    assert m.sum(1).tolist() == [1, 2, 3, 4, 5, 5, 5, 5, 5]
    assert m[8, :2].all() and not m[8, 2:6].any() and m[8, 6:].all()


def test_a_blank_model_spreads_its_attention_uniformly() -> None:
    lm = TransformerLM(5, 8, 2, 2, context=8)
    for b in lm.blocks:
        b.attn.qkv.weight.data[...] = 0
    r = sink_mass(lm, np.zeros((2, 8), int), start=3)
    assert r.mass.shape == (2, 2) and np.allclose(r.mass, r.uniform)
    assert abs(r.uniform - np.mean(1 / np.arange(4, 9))) < 1e-10


def test_start_must_leave_queries() -> None:
    with pytest.raises(ValueError, match="start"):
        sink_mass(TransformerLM(5, 8, 1, 2, context=4), np.zeros((1, 4), int), start=4)


def test_with_start_shifts_right_and_keeps_targets() -> None:
    x, y = with_start(np.array([[1, 2, 3], [4, 5, 6]]), start=0)
    assert x.tolist() == [[0, 1, 2], [0, 4, 5]] and y.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert x.dtype == np.int64 and y.dtype == np.int64
    with pytest.raises(ValueError):
        with_start(np.arange(3), start=0)


def test_the_checkpointed_model_matches_its_configuration() -> None:
    lm = sink_model()
    assert lm.context == SINK_MODEL["context"] and len(lm.blocks) == SINK_MODEL["n_layers"]
    assert all(p.data.dtype == np.float64 for p in lm.parameters())
    x, _ = with_start(np.ones((1, 8), int), start=lm.vocab - 1)
    assert np.isfinite(lm(x).data).all()
