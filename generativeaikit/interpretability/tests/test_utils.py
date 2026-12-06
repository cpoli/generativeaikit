"""Tests for the model helpers and checkpoint packing."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    AttentionClassifier,
    HookedTransformer,
    ModularMLP,
    SparseDictionary,
    ToyModel,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, pack, unpack
from generativeaikit.interpretability.utils.models import (
    class_logit,
    grid_segments,
    mlp_head,
    mlp_hidden,
    targets_of,
)


def test_targets_and_class_logit() -> None:
    assert targets_of(2, 3).tolist() == [2, 2, 2]
    assert targets_of(np.array([0, 1]), 2).tolist() == [0, 1]
    z = nn.Tensor(np.arange(6.0).reshape(2, 3))
    assert class_logit(z, np.array([2, 0])).item() == 5.0  # summed over the batch


def test_mlp_split() -> None:
    mlp = nn.MLP([3, 4, 5, 2], activation="relu", rng=0)
    x = np.random.default_rng(0).normal(size=(2, 3))
    with nn.no_grad():
        full = mlp(nn.Tensor(x)).data
        for k in range(3):
            assert np.allclose(mlp_head(mlp, k)(nn.Tensor(mlp_hidden(mlp, x, k))).data, full)
    with pytest.raises(ValueError, match="layer"):
        mlp_hidden(mlp, x, 3)
    with pytest.raises(ValueError, match="layer"):
        mlp_head(mlp, 3)


def test_grid_segments() -> None:
    seg = grid_segments(4, 2, 3)
    assert seg.shape == (48,) and set(seg.tolist()) == {0, 1, 2, 3}
    assert np.all(seg.reshape(4, 4, 3)[0, 0] == seg.reshape(4, 4, 3)[0, 1])
    with pytest.raises(ValueError, match="divide"):
        grid_segments(5, 2)


@pytest.mark.parametrize(
    "model, x",
    [
        (HookedTransformer(5, 8, 1, 2, 4, seed=0, n_out=3), np.array([[1, 2]])),
        (nn.MLP([3, 4, 2], activation="tanh", rng=0), nn.Tensor(np.ones((1, 3)))),
        (ModularMLP(5, 4, 6), np.array([[1, 2]])),
        (ToyModel(4, 2), nn.Tensor(np.ones((1, 4)))),
        (SparseDictionary(3, 4, d_out=2), nn.Tensor(np.ones((1, 3)))),
        (AttentionClassifier(6, 4), np.array([[1, 2]])),
    ],
)
def test_pack_round_trip(model: nn.Module, x: object) -> None:
    rebuilt = unpack(pack(model, "m"), "m")
    with nn.no_grad():
        assert np.allclose(rebuilt(x).data, model(x).data, atol=1e-5)


def test_pack_errors() -> None:
    with pytest.raises(TypeError, match="cannot pack"):
        pack(nn.Linear(2, 2), "x")
    with pytest.raises(ValueError, match="kind"):
        unpack({"x/config": np.array([9])}, "x")


def test_bundled_checkpoint_loads() -> None:
    arrays = checkpoint("superposition")
    assert np.allclose(arrays["sparsity"], [0.0, 0.7, 0.9, 0.97, 0.99])
    model = unpack(arrays, "wide")
    assert model.W.shape == (20, 5)
