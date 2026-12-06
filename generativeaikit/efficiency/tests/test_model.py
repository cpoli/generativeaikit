"""Tests for module surgery, the Shakespeare LM helpers and whole-model compression."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def tiny_gpt() -> nn.TinyGPT:
    return nn.TinyGPT(vocab=84, d_model=8, n_layers=1, n_heads=2, context=8, seed=0)


def test_linear_layers_and_submodule_surgery() -> None:
    gpt = tiny_gpt()
    names = [n for n, _ in ef.linear_layers(gpt)]
    assert names == [
        "blocks.0.attn.qkv",
        "blocks.0.attn.proj",
        "blocks.0.mlp.layers.0",
        "blocks.0.mlp.layers.1",
    ]
    new = nn.Linear(8, 8, rng=3)
    ef.set_submodule(gpt, "blocks.0.attn.proj", new)
    assert ef.get_submodule(gpt, "blocks.0.attn.proj") is new
    mlp = nn.MLP([2, 3, 1], rng=0)
    other = nn.Linear(2, 3, rng=1)
    ef.set_submodule(mlp, "layers.0", other)
    assert mlp.layers[0] is other
    with pytest.raises(KeyError):
        ef.get_submodule(gpt, "blocks.7")
    with pytest.raises(KeyError):
        ef.set_submodule(mlp, "layers.5", other)


def test_record_inputs_matches_manual_forward_and_restores() -> None:
    mlp = nn.MLP([3, 4, 2], rng=0)
    x = np.random.default_rng(0).normal(size=(5, 3))
    X = ef.record_inputs(mlp, ["layers.0", "layers.1"], lambda: mlp(nn.Tensor(x)))
    assert np.allclose(X["layers.0"], x)
    assert np.allclose(X["layers.1"], nn.gelu(mlp.layers[0](nn.Tensor(x))).data)
    assert "forward" not in vars(mlp.layers[0])


def test_corpus_perplexity_and_training() -> None:
    with pytest.raises(ValueError):
        ef.corpus("test")
    gpt = tiny_gpt()
    ids = ef.corpus("val")
    before = ef.perplexity(gpt, ids, windows=16)
    assert 70 < before < 100  # an untrained model is near uniform over 84 characters
    with pytest.raises(ValueError):
        ef.perplexity(gpt, ids[:20], windows=16)
    head = [gpt.blocks[0].mlp.layers[0].weight]
    frozen = gpt.blocks[0].attn.qkv.weight.data.copy()
    start = head[0].data.copy()
    res = ef.train_lm(gpt, ef.corpus("train"), steps=20, batch=8, params=head)
    assert len(res.losses) == 20 and not np.allclose(head[0].data, start)
    assert np.array_equal(gpt.blocks[0].attn.qkv.weight.data, frozen)


def test_load_gpt_is_trained_and_copy_is_independent() -> None:
    gpt = ef.load_gpt()
    assert ef.perplexity(gpt, ef.corpus("val"), windows=32) < 10
    twin = ef.copy_model(gpt)
    twin.blocks[0].attn.qkv.weight.data[:] = 0.0
    assert np.any(gpt.blocks[0].attn.qkv.weight.data != 0)


@pytest.mark.parametrize("sequential", [True, False])
def test_compress_model_identity_and_density(sequential: bool) -> None:
    mlp = nn.MLP([4, 8, 2], rng=0)
    x = nn.Tensor(np.random.default_rng(1).normal(size=(32, 4)))

    def keep(W: np.ndarray, X: np.ndarray) -> ef.CompressedLayer:
        return ef.CompressedLayer(weight=W, error=0.0)

    same = ef.compress_model(mlp, keep, x, sequential=sequential)
    assert same.density == 1.0 and np.allclose(same.model(x).data, mlp(x).data)
    pruned = ef.compress_model(
        mlp,
        lambda W, X: ef.magnitude_prune(W, X, 0.25),
        x,
        layers=["layers.0"],
        sequential=sequential,
    )
    assert pruned.density == 0.75 and list(pruned.errors) == ["layers.0"]
    assert np.count_nonzero(mlp.layers[0].weight.data) == 32  # original untouched


def test_sequential_gptq_sees_the_compressed_prefix() -> None:
    mlp = nn.MLP([6, 6, 6], rng=0)
    x = nn.Tensor(np.random.default_rng(2).normal(size=(64, 6)))

    def q(W: np.ndarray, X: np.ndarray) -> ef.CompressedLayer:
        return ef.gptq_quantize(W, X, 2)

    seq = ef.compress_model(mlp, q, x, sequential=True)
    par = ef.compress_model(mlp, q, x, sequential=False)
    assert np.allclose(seq.model.layers[0].weight.data, par.model.layers[0].weight.data)
    assert not np.allclose(seq.model.layers[1].weight.data, par.model.layers[1].weight.data)


def test_compress_model_rejects_non_linear() -> None:
    gpt = tiny_gpt()
    with pytest.raises(TypeError):
        ef.compress_model(
            gpt,
            lambda W, X: ef.CompressedLayer(W, 0.0),
            np.zeros((1, 4), int),
            layers=["blocks.0.attn"],
        )
