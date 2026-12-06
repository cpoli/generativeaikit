"""Tests for sparse autoencoders, transcoders and attribution graphs."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    HookedTransformer,
    SparseDictionary,
    attribution_graph,
    dictionary_stats,
    graph_influence,
    max_cosine,
    run_with_cache,
    train_dictionary,
)


def test_dictionary_shapes_and_tied_init() -> None:
    sae = SparseDictionary(3, 5, seed=0)
    assert np.allclose(sae.W_enc.data, sae.W_dec.data.T)
    assert np.allclose(np.linalg.norm(sae.decoder(), axis=1), 1.0)
    tc = SparseDictionary(3, 5, d_out=2, seed=0)
    assert tc.W_enc.shape == (3, 5) and tc.decoder().shape == (5, 2)
    x = np.random.default_rng(0).normal(size=(4, 3))
    codes = np.maximum(x @ tc.W_enc.data + tc.b_enc.data, 0)
    assert np.allclose(tc(nn.Tensor(x)).data, codes @ tc.decoder() + tc.b_dec.data)


def test_sae_recovers_planted_features() -> None:
    rng = np.random.default_rng(0)
    true = rng.normal(size=(6, 4))
    true /= np.linalg.norm(true, axis=1, keepdims=True)
    on = rng.random((800, 6)) < 0.15
    x = (on * rng.random((800, 6))) @ true
    sae = train_dictionary(x, n_latents=12, l1=3e-3, steps=600, lr=1e-2, seed=0)
    assert np.median(max_cosine(sae.decoder(), true)) > 0.85
    stats = dictionary_stats(sae, x)
    assert stats.explained_variance > 0.8 and 0 <= stats.dead_fraction <= 1


def test_transcoder_and_length_error() -> None:
    x = np.random.default_rng(1).normal(size=(50, 2))
    tc = train_dictionary(x, 2 * x[:, :1], n_latents=4, steps=10)
    assert dictionary_stats(tc, x, 2 * x[:, :1]).mse >= 0
    with pytest.raises(ValueError, match="targets"):
        train_dictionary(x, x[:10])


def _graph_checks(model: HookedTransformer, threshold: float) -> None:
    ids = np.array([[1, 3, 2]])
    tcs = [SparseDictionary(8, 6, seed=i) for i in range(model.n_layers)]
    g = attribution_graph(model, tcs, ids, target=4, threshold=threshold)
    assert np.allclose(g.values, g.baseline + g.adjacency.sum(axis=1))
    if threshold == 0.0:  # exact replacement: the graph's logit is the model's
        with nn.no_grad():
            assert abs(g.values[-1] - model(ids).data[0, -1, 4]) < 1e-9
    assert g.kinds[-1] == "output" and g.labels[0] == "emb@0"
    infl = graph_influence(g)
    assert infl.shape == (len(g.labels),) and infl[-1] == 0.0


def test_attribution_graph_layernorm(full: HookedTransformer) -> None:
    _graph_checks(full, 0.0)


def test_attribution_graph_no_norm_and_high_threshold() -> None:
    m = HookedTransformer(7, 8, 2, 2, 8, seed=3, norm=False)
    _graph_checks(m, 0.0)
    _graph_checks(m, 1e9)  # no feature survives: only embeddings and errors remain


def test_attribution_graph_errors(full: HookedTransformer, attn_only: HookedTransformer) -> None:
    tcs = [SparseDictionary(8, 4) for _ in range(2)]
    with pytest.raises(ValueError, match="one prompt"):
        attribution_graph(full, tcs, np.array([[1, 2], [2, 3]]), 0)
    with pytest.raises(ValueError, match="transcoder"):
        attribution_graph(full, tcs[:1], np.array([[1, 2]]), 0)
    with pytest.raises(ValueError, match="transcoder"):
        attribution_graph(attn_only, tcs, np.array([[1, 2]]), 0)
    assert run_with_cache  # re-exported
