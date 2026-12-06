"""Tests for magnitude masks, the masked optimizer and iterative pruning with rewinding."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def test_masks_compound_and_keep_the_largest() -> None:
    mlp = nn.MLP([6, 10, 3], rng=0)
    m1 = ef.magnitude_masks(mlp, 0.5)
    m2 = ef.magnitude_masks(mlp, 0.5, m1)
    W = mlp.layers[0].weight.data
    assert m1["layers.0"].sum() == 30 and m2["layers.0"].sum() == 15
    assert np.all(m2["layers.0"] <= m1["layers.0"])
    assert np.abs(W[m1["layers.0"]]).min() >= np.abs(W[~m1["layers.0"]]).max()
    only = ef.magnitude_masks(mlp, 0.5, layers=["layers.1"])
    assert list(only) == ["layers.1"]
    with pytest.raises(TypeError):
        ef.magnitude_masks(nn.TinyGPT(8, 8, 1, 2, 4, seed=0), 0.5, layers=["blocks.0.attn"])


def test_masked_optimizer_keeps_pruned_weights_zero_under_adamw() -> None:
    mlp = nn.MLP([4, 8, 2], rng=0)
    masks = ef.magnitude_masks(mlp, 0.6)
    opt = ef.MaskedOptimizer(nn.AdamW(mlp.parameters(), lr=0.05), mlp, masks)
    x = np.random.default_rng(0).normal(size=(16, 4))
    res = nn.train(
        mlp, [x] * 30, lambda m, b: (m(nn.Tensor(b)) ** 2).mean(), opt, 30, schedule=lambda s: 0.05
    )
    assert res.losses[-1] < res.losses[0]
    for name, keep in masks.items():
        W = ef.get_submodule(mlp, name).weight.data
        assert np.all(W[~keep] == 0) and np.all(W[keep] != 0)
    mlp.layers[0].weight.grad = None  # a weight without a gradient is left alone
    opt.step()
    assert np.all(mlp.layers[0].weight.data[~masks["layers.0"]] == 0)
    with pytest.raises(ValueError):
        ef.MaskedOptimizer(nn.SGD(mlp.layers[1].parameters(), 0.1), mlp, masks)


def test_find_ticket_rewinds_to_init_with_geometric_density() -> None:
    mlp = nn.MLP([4, 16, 2], rng=0)
    init = mlp.state_dict()
    seen: list[dict[str, np.ndarray]] = []

    def train(m: nn.Module, masks: dict[str, np.ndarray]) -> float:
        W = m.layers[0].weight.data
        # Every round starts from the original initialization, masked.
        assert np.allclose(W, np.where(masks["layers.0"], init["layers.0.weight"], 0.0))
        seen.append(masks)
        trained = np.arange(1.0, W.size + 1).reshape(W.shape)  # "training"
        m.layers[0].weight.data = np.where(masks["layers.0"], trained, 0.0)
        return float(np.mean(masks["layers.0"]))

    t = ef.find_ticket(mlp, train, rounds=3, rate=0.5)
    assert t.density.tolist() == [1.0, 0.5, 0.25, 0.125]
    assert np.allclose(t.scores, t.density)
    assert len(seen) == 4 and set(t.init) == set(init)
    # The trained magnitudes (the index) decide: the last weights survive.
    assert t.masks["layers.0"].ravel()[-8:].all()
