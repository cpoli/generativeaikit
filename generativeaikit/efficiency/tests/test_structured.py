"""Tests for the removal of attention heads, hidden neurons and layers."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


@pytest.fixture(scope="module")
def model() -> nn.TinyGPT:
    return ef.load_gpt()


@pytest.fixture(scope="module")
def ids() -> np.ndarray:
    return ef.corpus("val")[None, :24]


def test_pruned_attention_equals_silenced_heads() -> None:
    full = nn.CausalSelfAttention(12, 4, rng=0)
    x = nn.Tensor(np.random.default_rng(0).normal(size=(2, 7, 12)))
    small = ef.PrunedAttention(full, [0, 3])
    full.proj.weight.data[3:9] = 0.0  # heads 1 and 2
    assert np.allclose(small(x).data, full(x).data, rtol=1e-6)


@pytest.mark.parametrize("causal", [True, False])
def test_pruned_attention_follows_mask_and_options(causal: bool) -> None:
    full = nn.CausalSelfAttention(12, 4, bias=False, causal=causal, rng=0)
    x = nn.Tensor(np.random.default_rng(0).normal(size=(2, 7, 12)))
    mask = np.arange(7) == 2  # no token may look at the third one...
    mask = np.broadcast_to(mask, (7, 7)) & ~np.eye(7, dtype=bool)  # ...except itself
    small = ef.PrunedAttention(full, [0, 3])
    assert small.qkv.bias is None and small.proj.bias is None
    full.proj.weight.data[3:9] = 0.0  # heads 1 and 2
    assert np.allclose(small(x, mask).data, full(x, mask).data, rtol=1e-6)
    assert not np.allclose(small(x, mask).data, small(x).data)


def test_pruned_attention_cache_matches_full_pass() -> None:
    small = ef.PrunedAttention(nn.CausalSelfAttention(8, 4, rng=0), [1, 2])
    x = np.random.default_rng(0).normal(size=(1, 6, 8))
    cache = nn.KVCache()
    steps = [small(nn.Tensor(x[:, t : t + 1]), kv_cache=cache).data for t in range(6)]
    assert np.allclose(np.concatenate(steps, axis=1), small(nn.Tensor(x)).data, rtol=1e-6)


@pytest.mark.parametrize("heads", [[], [0, 0], [4], [-1]])
def test_pruned_attention_rejects_bad_heads(heads: list[int]) -> None:
    with pytest.raises(ValueError, match="distinct"):
        ef.PrunedAttention(nn.CausalSelfAttention(8, 4, rng=0), heads)


def test_keeping_everything_changes_nothing(model: nn.TinyGPT, ids: np.ndarray) -> None:
    want = model(ids).data
    for same in (
        ef.prune_heads(model, [range(4), range(4)]),
        ef.prune_neurons(model, 0.0),
        ef.keep_layers(model, [0, 1]),
    ):
        assert np.allclose(same(ids).data, want, rtol=1e-6, atol=1e-12)


def test_pruning_shrinks_a_copy(model: nn.TinyGPT, ids: np.ndarray) -> None:
    size, want = model.num_parameters(), model(ids).data.copy()
    for small in (
        ef.prune_heads(model, [[0], [1, 2]]),
        ef.prune_neurons(model, 0.5),
        ef.keep_layers(model, [1]),
    ):
        assert small.num_parameters() < size
        assert small(ids).shape == want.shape
    assert model.num_parameters() == size
    assert np.allclose(model(ids).data, want, rtol=1e-6)


def test_prune_neurons_drops_the_smallest(model: nn.TinyGPT) -> None:
    norm = np.abs(model.blocks[0].mlp.layers[0].weight.data).sum(axis=0)
    kept = np.abs(ef.prune_neurons(model, 0.25).blocks[0].mlp.layers[0].weight.data).sum(axis=0)
    assert np.allclose(np.sort(kept), np.sort(norm)[norm.size // 4 :], rtol=1e-6)


def test_head_importance_is_the_gate_derivative(model: nn.TinyGPT) -> None:
    text = ef.corpus("val")
    T, d = model.config.context, model.config.d_model // model.config.n_heads
    got = ef.head_importance(model, text, batches=1, batch=4, seed=0)[1, 2]
    start = np.random.default_rng(0).integers(0, text.size - T, size=4)[:, None] + np.arange(T)
    loss = []
    for gate in (1 + 1e-4, 1 - 1e-4):
        probe = ef.keep_layers(model, [0, 1])
        probe.blocks[1].attn.proj.weight.data[2 * d : 3 * d] *= gate
        loss.append(probe.loss(text[start], text[start + 1]).item())
    assert np.isclose(got, abs(loss[0] - loss[1]) / 2e-4, rtol=1e-4)


def test_invalid_arguments(model: nn.TinyGPT) -> None:
    with pytest.raises(ValueError, match="2 layers"):
        ef.prune_heads(model, [[0]])
    with pytest.raises(ValueError, match="fraction"):
        ef.prune_neurons(model, 1.0)
    for layers in ([], [2]):
        with pytest.raises(ValueError, match="layers"):
            ef.keep_layers(model, layers)
