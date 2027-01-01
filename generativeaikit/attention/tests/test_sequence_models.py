"""Pointer networks, early self-attention, the encoder-decoder transformer and Transformer-XL."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention import (
    CrossAttention,
    DecomposableAttention,
    EncoderDecoder,
    PointerNetwork,
    StructuredSelfAttention,
    TransformerXL,
    XLAttention,
    redundancy_penalty,
)


def test_pointer_probabilities_sum_to_one_and_skip_used_positions() -> None:
    x = np.random.default_rng(0).random((3, 6, 1))
    order = np.argsort(x[:, :, 0], axis=1)
    net = PointerNetwork(1, 8, rng=0)
    p = net(x, order).data
    assert np.allclose(p.sum(-1), 1.0, rtol=1e-6)
    for t in range(1, 6):
        assert np.allclose(p[np.arange(3), t, order[:, t - 1]], 0.0, atol=1e-12)
    picked = np.take_along_axis(p, order[:, :, None], axis=2)
    assert np.isclose(float(net.loss(x, order).data), -np.log(picked).mean(), rtol=1e-6)
    assert np.array_equal(np.sort(net.decode(x), axis=1), np.tile(np.arange(6), (3, 1)))


def test_decomposable_attention_ignores_word_order() -> None:
    net = DecomposableAttention(12, 8, 2, rng=0)
    a, b = np.array([[1, 2, 3, 4]]), np.array([[5, 2, 7]])
    out = net(a, b).data
    assert out.shape == (1, 2)
    assert np.allclose(net(a[:, ::-1], b[:, [2, 0, 1]]).data, out, rtol=1e-6)


def test_structured_attention_rows_are_distributions_and_give_the_matrix() -> None:
    h = nn.Tensor(np.random.default_rng(0).normal(size=(2, 7, 8)))
    m, a = StructuredSelfAttention(8, 5, 3, rng=0)(h)
    assert np.allclose(a.data.sum(-1), 1.0, rtol=1e-6)
    assert np.allclose(m.data, a.data @ h.data, rtol=1e-6)


def test_redundancy_penalty_limits() -> None:
    same, apart = np.zeros((1, 3, 5)), np.zeros((1, 3, 5))
    same[:, :, 2] = 1.0
    apart[0, np.arange(3), np.arange(3)] = 1.0
    assert np.isclose(float(redundancy_penalty(nn.Tensor(same)).data), 6.0, rtol=1e-6)
    assert np.isclose(float(redundancy_penalty(nn.Tensor(apart)).data), 0.0, atol=1e-12)


def test_cross_attention_ignores_masked_memory() -> None:
    g = np.random.default_rng(0)
    x, memory = nn.Tensor(g.normal(size=(1, 3, 8))), g.normal(size=(1, 5, 8))
    layer = CrossAttention(8, 2, rng=0)
    mask = np.array([[False, False, False, True, True]])
    p = layer.probs(x, nn.Tensor(memory), mask)
    assert p.shape == (1, 2, 3, 5)
    assert np.allclose(p[..., 3:], 0.0, atol=1e-12) and np.allclose(p.sum(-1), 1.0, rtol=1e-6)
    short = layer(x, nn.Tensor(memory[:, :3])).data
    assert np.allclose(layer(x, nn.Tensor(memory), mask).data, short, rtol=1e-6)
    with pytest.raises(ValueError, match="divisible"):
        CrossAttention(8, 3)


def test_encoder_decoder_is_causal_in_the_target_and_greedy_in_translate() -> None:
    net = EncoderDecoder(9, 16, 2, 2, rng=0)
    g = np.random.default_rng(0)
    src, tgt = g.integers(0, 9, (2, 5)), g.integers(0, 9, (2, 4))
    base = net(src, tgt).data
    changed = tgt.copy()
    changed[:, 2] = (changed[:, 2] + 1) % 9
    out = net(src, changed).data
    assert np.allclose(out[:, :2], base[:, :2], rtol=1e-6)
    assert not np.allclose(out[:, 2:], base[:, 2:], rtol=1e-6)
    y = net.translate(src, 4)
    assert np.array_equal(net(src, net.shift(y)).data.argmax(-1), y)
    maps = net.cross_attention(src, tgt)
    assert maps.shape == (2, 2, 2, 4, 5) and np.allclose(maps.sum(-1), 1.0, rtol=1e-6)


def test_encoder_decoder_loss_is_the_mean_surprise_of_the_target() -> None:
    net = EncoderDecoder(9, 16, 2, 2, rng=0)
    g = np.random.default_rng(0)
    src, tgt = g.integers(0, 9, (2, 5)), g.integers(0, 9, (2, 4))
    logits = net(src, net.shift(tgt)).data
    log_p = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    want = -np.take_along_axis(log_p, tgt[:, :, None], axis=2).mean()
    assert np.isclose(float(net.loss(src, tgt).data), want, rtol=1e-6)


def test_xl_attention_rejects_an_indivisible_width() -> None:
    with pytest.raises(ValueError, match="divisible"):
        XLAttention(8, 3)


def test_xl_attention_is_causal_and_depends_on_distance_only() -> None:
    layer = XLAttention(8, 2, rng=0)
    x = np.random.default_rng(0).normal(size=(1, 6, 8))
    full = layer(nn.Tensor(x)).data
    split = layer(nn.Tensor(x[:, 4:]), nn.Tensor(x[:, :4])).data
    assert np.allclose(split, full[:, 4:], rtol=1e-6)
    later = x.copy()
    later[:, 5] += 1.0
    assert np.allclose(layer(nn.Tensor(later)).data[:, :5], full[:, :5], rtol=1e-6)


def test_transformer_xl_memory_reproduces_the_unsegmented_pass() -> None:
    tokens = np.random.default_rng(0).integers(0, 7, (2, 13))
    net = TransformerXL(7, 16, 2, 2, memory=12, seed=0)
    whole, a = net.segment_losses(tokens, 12)
    parts, b = net.segment_losses(tokens, 4)
    assert np.allclose(a, b, rtol=1e-6)
    assert np.isclose(float(whole.data), float(parts.data), rtol=1e-6)
    forgetful = TransformerXL(7, 16, 2, 2, memory=0, seed=0)
    c = forgetful.segment_losses(tokens, 4)[1]
    assert np.allclose(a[:4], c[:4], rtol=1e-6) and not np.allclose(a[4:], c[4:], rtol=1e-3)


def test_transformer_xl_sends_no_gradient_into_the_memory() -> None:
    net = TransformerXL(7, 16, 1, 2, memory=4, seed=0)
    memories = net(np.array([[1, 2, 3, 4]]))[1]
    assert [m.shape for m in memories] == [(1, 4, 16)]
    assert not any(m.requires_grad for m in memories)
