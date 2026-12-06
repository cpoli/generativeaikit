"""Tests for the toy models of superposition."""

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    ToyModel,
    feature_dimensionality,
    sparse_features,
    train_toy_model,
)


def test_toy_model_forward() -> None:
    m = ToyModel(4, 2, seed=0)
    x = np.random.default_rng(0).random((3, 4))
    W, b = m.W.data, m.b.data
    assert np.allclose(m(nn.Tensor(x)).data, np.maximum(x @ W @ W.T + b, 0))


def test_sparse_features() -> None:
    x = sparse_features(500, 3, 0.0, seed=1)
    assert np.all(x > 0) and x.max() < 1
    assert np.all(sparse_features(10, 3, 1.0) == 0)


def test_dense_features_get_principal_dims() -> None:
    m = train_toy_model(3, 1, 0.0, importance_decay=0.5, steps=300, seed=0)
    norms = np.linalg.norm(m.W.data, axis=1)
    assert norms[0] > 0.8 and norms[1:].max() < 0.3


def test_sparse_features_superpose() -> None:
    m = train_toy_model(5, 2, 0.95, importance_decay=1.0, steps=600, batch=256, lr=3e-2, seed=0)
    represented = (np.linalg.norm(m.W.data, axis=1) > 0.5).sum()
    assert represented > 2  # more features than dimensions


def test_feature_dimensionality() -> None:
    W = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 0.0]])
    assert np.allclose(feature_dimensionality(W), [1.0, 0.5, 0.5, 0.0])
    theta = 2 * np.pi * np.arange(5) / 5
    pent = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    assert np.allclose(feature_dimensionality(pent), 2 / 5)
