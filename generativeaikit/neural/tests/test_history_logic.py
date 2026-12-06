"""Threshold logic, the perceptron rule and LMS (neural history modules)."""

import itertools

import numpy as np
import pytest

from generativeaikit.neural.systems.history import (
    GATES,
    PerceptronResult,
    gate,
    least_squares,
    lms,
    novikoff_bound,
    perceptron,
    perceptron_predict,
    threshold_unit,
    xor_network,
)

BITS2 = np.array(list(itertools.product([0, 1], repeat=2)))
TRUTH = {
    "AND": lambda a, b: a & b,
    "OR": lambda a, b: a | b,
    "NAND": lambda a, b: 1 - (a & b),
    "NOR": lambda a, b: 1 - (a | b),
}


@pytest.mark.parametrize("name", sorted(TRUTH))
def test_two_input_gates_match_truth_tables(name):
    assert np.array_equal(gate(name, BITS2), TRUTH[name](BITS2[:, 0], BITS2[:, 1]))


def test_not_gate_and_xor_network():
    assert np.array_equal(gate("NOT", np.array([[0], [1]])), [1, 0])
    assert np.array_equal(xor_network(BITS2), BITS2[:, 0] ^ BITS2[:, 1])


def test_no_single_threshold_unit_computes_xor():
    # Minsky and Papert: search a grid of weights and thresholds exhaustively.
    grid = np.arange(-3, 4)
    target = BITS2[:, 0] ^ BITS2[:, 1]
    for w1, w2, t in itertools.product(grid, grid, grid):
        assert not np.array_equal(threshold_unit(BITS2, (w1, w2), t), target)


def test_threshold_validation():
    with pytest.raises(ValueError, match="weights"):
        threshold_unit(BITS2, (1.0,), 1.0)
    with pytest.raises(ValueError, match="gate"):
        gate("XOR", BITS2)
    assert set(GATES) == {"AND", "OR", "NAND", "NOR", "NOT"}


def _separable(n=60, margin=0.3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(4 * n, 2))
    s = X @ np.array([1.0, -0.5]) + 0.2
    keep = np.abs(s) / np.linalg.norm([1.0, -0.5, 0.2]) > margin
    return X[keep], np.where(s[keep] > 0, 1.0, -1.0)


def test_perceptron_separates_and_respects_novikoff_bound():
    X, y = _separable()
    r = perceptron(X, y, epochs=200, seed=3)
    assert r.converged
    assert np.array_equal(perceptron_predict(r, X), y)
    bound = novikoff_bound(X, y, np.array([1.0, -0.5]), 0.2)
    assert 0 < r.total_mistakes <= bound
    for seed in range(5):  # the bound holds for every visiting order
        assert perceptron(X, y, epochs=200, seed=seed).total_mistakes <= bound


def test_perceptron_lr_only_rescales_weights():
    X, y = _separable()
    a, b = perceptron(X, y, lr=1.0, seed=1), perceptron(X, y, lr=0.25, seed=1)
    assert np.array_equal(a.mistakes, b.mistakes)
    assert np.allclose(a.weights * 0.25, b.weights) and abs(a.bias * 0.25 - b.bias) < 1e-10


def test_perceptron_never_converges_on_xor():
    y = np.where(BITS2[:, 0] ^ BITS2[:, 1], 1.0, -1.0)
    r = perceptron(BITS2.astype(float), y, epochs=30)
    assert not r.converged and len(r.mistakes) == 30 and (r.mistakes > 0).all()


def test_perceptron_result_and_validation():
    r = PerceptronResult(np.zeros(2), 0.0, np.array([3, 1, 0]), True)
    assert r.total_mistakes == 4
    X = BITS2.astype(float)
    with pytest.raises(ValueError, match="labels"):
        perceptron(X, np.array([0.0, 1.0, 1.0, 0.0]))
    with pytest.raises(ValueError, match="separate"):
        novikoff_bound(X, np.array([-1.0, 1.0, 1.0, -1.0]), np.array([1.0, 1.0]), -1.0)


def test_lms_converges_to_least_squares_on_noisy_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    d = X @ np.array([0.5, -1.0, 2.0]) + 0.3 + 0.5 * rng.normal(size=200)
    w_star, b_star = least_squares(X, d)
    r = lms(X, d, lr=0.002, epochs=60, seed=1)
    assert np.allclose(r.weights, w_star, atol=0.02) and abs(r.bias - b_star) < 0.02
    best = np.mean((d - X @ w_star - b_star) ** 2)
    assert r.mse[-1] < r.mse[0] and r.mse[-1] - best < 1e-3


def test_lms_diverges_above_the_stability_limit():
    X = np.array([[1.0], [2.0], [3.0]])
    with np.errstate(over="ignore", invalid="ignore"):
        r = lms(X, X[:, 0], lr=1.0, epochs=20)
    assert not np.isfinite(r.mse[-1]) or r.mse[-1] > 1e6
