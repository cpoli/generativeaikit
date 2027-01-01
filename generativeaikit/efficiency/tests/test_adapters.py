"""Tests for bottleneck adapters and prefix tuning."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def _gpt() -> nn.TinyGPT:
    return nn.TinyGPT(vocab=7, d_model=8, n_layers=2, n_heads=2, context=6, seed=0)


def test_apply_adapters_starts_at_the_base_and_trains_only_the_adapters() -> None:
    gpt, x = _gpt(), np.random.default_rng(0).integers(0, 7, (3, 6))
    before = [p.data.copy() for p in gpt.parameters()]
    model = ef.apply_adapters(gpt, bottleneck=2)
    assert np.allclose(model(x).data, gpt(x).data)
    params = ef.trainable_parameters(model)
    assert sum(p.size for p in params) == 4 * (2 * 2 * 8 + 2 + 8)
    opt = nn.Adam(params, lr=1e-2)
    for _ in range(2):  # the first step moves only the zero layer
        opt.zero_grad()
        model(x).sum().backward()
        opt.step()
    assert not np.allclose(model(x).data, gpt(x).data)
    layer = model.blocks[0].attn.proj
    assert np.array_equal(layer.base.weight.data, gpt.blocks[0].attn.proj.weight.data)
    assert all(np.array_equal(a, p.data) for a, p in zip(before, gpt.parameters(), strict=True))


def test_apply_adapters_targets() -> None:
    model = ef.apply_adapters(_gpt(), 3, targets=["blocks.1.attn.qkv"])
    assert sum(p.size for p in ef.trainable_parameters(model)) == 2 * 3 * 24 + 3 + 24
    with pytest.raises(TypeError):
        ef.apply_adapters(_gpt(), 3, targets=["blocks.1.ln1"])
    with pytest.raises(ValueError):
        ef.apply_adapters(nn.MLP([2, 3, 2], rng=0), 3)


def test_prefix_is_seen_by_every_token_and_stays_causal() -> None:
    base = nn.CausalSelfAttention(8, 2, rng=0)
    layer = ef.PrefixAttention(base, length=3, rng=1)
    x = np.random.default_rng(0).normal(size=(2, 5, 8))
    out = layer(nn.Tensor(x)).data
    changed = x.copy()
    changed[:, 3:] += 1.0
    assert np.allclose(layer(nn.Tensor(changed)).data[:, :3], out[:, :3])
    layer.values.data[:] += 1.0
    assert np.all(np.abs(layer(nn.Tensor(x)).data - out).max(axis=-1) > 1e-6)
    layer.keys.data[:] = 0.0
    hidden = np.zeros((5, 8), dtype=bool)
    hidden[:, :3] = True  # blocking the prefix gives back the base layer
    assert np.allclose(layer(nn.Tensor(x), mask=hidden).data, base(nn.Tensor(x)).data)
    with pytest.raises(ValueError):
        layer(nn.Tensor(x), kv_cache=nn.KVCache())


def test_apply_prefix_trains_only_the_prefix() -> None:
    gpt, x = _gpt(), np.zeros((2, 6), dtype=int)
    model = ef.apply_prefix(gpt, length=3)
    params = ef.trainable_parameters(model)
    assert sum(p.size for p in params) == 2 * 2 * 3 * 8
    model(x).sum().backward()
    assert all(p.grad is not None and np.any(p.grad) for p in params)
    with pytest.raises(ValueError):
        ef.apply_prefix(nn.MLP([2, 3, 2], rng=0), 3)
