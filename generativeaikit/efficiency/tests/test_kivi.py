"""Tests for the quantized key-value cache."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def test_minmax_keeps_the_extremes_and_rounds_to_the_nearest() -> None:
    x = np.random.default_rng(0).normal(5.0, 1.0, size=(6, 50))
    q = ef.minmax_quantize(x, bits=3, axis=1)
    low, step = x.min(axis=1, keepdims=True), np.ptp(x, axis=1, keepdims=True) / 7
    levels = low[..., None] + step[..., None] * np.arange(8)
    assert np.allclose(np.abs(q - x), np.abs(levels - x[..., None]).min(-1), rtol=1e-6, atol=1e-12)
    assert np.allclose([q.min(1), q.max(1)], [x.min(1), x.max(1)], rtol=1e-6)


def test_minmax_constant_input() -> None:
    assert np.allclose(ef.minmax_quantize(np.full(4, 0.3), bits=2), 0.3, rtol=1e-6)


def test_cache_rounds_only_complete_old_groups() -> None:
    rng = np.random.default_rng(0)
    k, v = rng.normal(size=(2, 2, 2, 15, 4))
    cache = ef.QuantizedKVCache(bits=2, group=4, residual=5)
    for t in range(15):
        cache.update(nn.Tensor(k[:, :, t : t + 1]), nn.Tensor(v[:, :, t : t + 1]))
    assert (cache.length, cache.quantized) == (15, 8)
    assert np.allclose(cache.k.data[:, :, 8:], k[:, :, 8:], rtol=1e-6)
    assert np.allclose(
        cache.k.data[:, :, 4:8], ef.minmax_quantize(k[:, :, 4:8], 2, axis=-2), rtol=1e-6
    )
    assert np.allclose(
        cache.v.data[:, :, 4:8], ef.minmax_quantize(v[:, :, 4:8], 2, axis=(1, 3)), rtol=1e-6
    )


def test_cache_does_not_modify_its_input() -> None:
    k = nn.Tensor(np.random.default_rng(0).normal(size=(1, 1, 4, 2)))
    before = k.data.copy()
    ef.QuantizedKVCache(bits=1, group=4, residual=0).update(k, k)
    assert np.allclose(k.data, before, rtol=1e-6)


def test_many_bits_reproduce_the_model() -> None:
    model, ids = ef.load_gpt(), ef.corpus("val")[None, :24]
    cache = [ef.QuantizedKVCache(bits=24, group=4, residual=0) for _ in model.blocks]
    with nn.no_grad():
        out = [model(ids[:, t : t + 1], cache).data for t in range(24)]
        assert np.allclose(np.concatenate(out, axis=1), model(ids).data, atol=1e-4)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="grid"):
        ef.QuantizedKVCache(key_grid="row")
    with pytest.raises(ValueError, match="bits"):
        ef.QuantizedKVCache(bits=0)
