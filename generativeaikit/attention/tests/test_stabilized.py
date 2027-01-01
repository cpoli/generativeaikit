"""Normalized and differential attention, and YaRN."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention import (
    DifferentialAttention,
    QKNormAttention,
    RotaryAttention,
    SelfAttention,
    YaRNAttention,
    yarn_frequencies,
    yarn_temperature,
)


@pytest.mark.parametrize("cls", [QKNormAttention, DifferentialAttention, YaRNAttention])
def test_cached_steps_match_the_full_pass(cls: type[SelfAttention], x: nn.Tensor) -> None:
    layer = cls(x.shape[-1], 2, rng=0)
    full = layer(x).data
    cache = nn.KVCache()
    steps = [layer(x[:, t : t + 1], kv_cache=cache).data for t in range(x.shape[1])]
    assert np.allclose(np.concatenate(steps, axis=1), full, rtol=1e-6)


def test_qk_norm_ignores_the_size_of_the_projections(x: nn.Tensor) -> None:
    layer = QKNormAttention(8, 2, rng=0, bias=False)
    before = layer.probs(x)
    layer.qkv.weight.data[:, :16] *= 100.0
    assert np.allclose(layer.probs(x), before, rtol=1e-6)


def test_qk_norm_logits_are_bounded_by_the_gain(x: nn.Tensor) -> None:
    layer = QKNormAttention(8, 2, rng=0, causal=False, gain=3.0)
    q, k, _ = layer.project(x, None)
    logits = q.data @ np.swapaxes(k.data, -1, -2) / np.sqrt(layer.head_dim)
    assert np.abs(logits).max() <= 3.0 * (1 + 1e-9)


def test_differential_rows_sum_to_one_minus_lambda(x: nn.Tensor) -> None:
    layer = DifferentialAttention(8, 2, rng=0, lambda_init=0.5)
    lam = float(layer.mix().data)
    assert np.allclose(layer.probs(x).sum(-1), 1.0 - lam, rtol=1e-6)
    layer.lam.data[:] = 0.0
    assert np.isclose(float(layer.mix().data), 0.5, rtol=1e-6)
    with pytest.raises(ValueError, match="lambda_init"):
        DifferentialAttention(8, 2, lambda_init=1.0)


def test_yarn_keeps_fast_pairs_and_interpolates_slow_ones() -> None:
    theta = 10000.0 ** (-np.arange(0, 64, 2) / 64)
    f = yarn_frequencies(64, 8.0, 2048)
    turns = 2048 * theta / (2 * np.pi)
    assert np.allclose(f[turns > 32], theta[turns > 32], rtol=1e-6)
    assert np.allclose(f[turns < 1], theta[turns < 1] / 8.0, rtol=1e-6)
    assert np.allclose(yarn_frequencies(64, 1.0, 2048), theta, rtol=1e-6)
    assert np.isclose(yarn_temperature(1.0), 1.0, rtol=1e-6)
    with pytest.raises(ValueError, match="scale"):
        yarn_frequencies(64, 0.5, 2048)


def test_yarn_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="even head dimension"):
        yarn_frequencies(63, 2.0, 2048)
    with pytest.raises(ValueError, match="beta_fast"):
        yarn_frequencies(64, 2.0, 2048, beta_fast=1.0, beta_slow=1.0)
    with pytest.raises(ValueError, match="scale"):
        yarn_temperature(0.5)


def test_yarn_without_extension_is_rope(x: nn.Tensor) -> None:
    rope, yarn = RotaryAttention(8, 2, rng=0), YaRNAttention(8, 2, rng=0)
    assert np.allclose(yarn(x).data, rope(x).data, rtol=1e-6)
