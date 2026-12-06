"""Hopfield memories: energy descent, capacity and the attention identity."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit import recurrent as rc


def test_hebbian_weights_are_symmetric_with_zero_diagonal():
    net = rc.hebbian(rc.random_patterns(3, 20, 0))
    assert np.allclose(net.weights, net.weights.T) and np.all(np.diag(net.weights) == 0)


def test_recall_lowers_energy_and_repairs_a_corrupted_pattern():
    X = rc.random_patterns(3, 60, 1)
    net = rc.hebbian(X)
    cue = X[0].copy()
    cue[:12] *= -1
    rec = rc.hopfield_recall(net, cue, sweeps=4, seed=2)
    assert np.all(np.diff(rec.energies) <= 1e-12)
    assert np.array_equal(rec.final, X[0])


def test_recall_zero_field_keeps_spin():
    net = rc.hebbian(np.array([[1.0, 1.0], [1.0, -1.0]]))  # W = 0
    assert np.array_equal(rc.hopfield_recall(net, np.array([1.0, -1.0]), 1).final, [1.0, -1.0])


def test_capacity_collapses_above_critical_load():
    curve = rc.capacity_curve(200, np.array([0.05, 0.3]), seed=0)
    assert curve.success[0] > 0.97 and curve.success[1] < 0.8


def test_input_checks():
    with pytest.raises(ValueError):
        rc.hebbian(np.array([[1.0, 0.5]]))
    with pytest.raises(ValueError):
        rc.hebbian(np.array([1.0, -1.0]))
    net = rc.hebbian(rc.random_patterns(1, 4, 0))
    with pytest.raises(ValueError):
        rc.hopfield_recall(net, np.ones(3))


def test_modern_update_is_scaled_dot_product_attention():
    rng = np.random.default_rng(3)
    X, xi, beta, d = rng.normal(size=(7, 5)), rng.normal(size=5), 2.0, 5
    q = nn.Tensor((beta * np.sqrt(d) * xi)[None, None])
    kv = nn.Tensor(X[None])
    attn = nn.scaled_dot_product_attention(q, kv, kv, None).data[0, 0]
    assert np.allclose(rc.modern_update(X, xi, beta), attn)


def test_modern_energy_descends_and_retrieves_in_one_step():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    xi = X[3] + 0.3 * rng.normal(size=16)
    rec = rc.modern_retrieve(4.0 * X, xi, 8.0, steps=4)
    assert np.all(np.diff(rec.energies) <= 1e-12)
    one = rc.modern_update(4.0 * X, xi, 32.0)
    assert np.linalg.norm(one - 4.0 * X[3]) < 1e-5  # large beta: one step retrieves
