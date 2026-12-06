"""Tests for Shapley values and LIME."""

from itertools import permutations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    all_coalitions,
    coalition_values,
    exact_shapley,
    kernel_shap,
    lime,
    score_function,
)


def f4(inputs: np.ndarray) -> np.ndarray:
    return inputs[:, 0] * inputs[:, 1] + 2 * inputs[:, 2] - inputs[:, 3] ** 2 + inputs[:, 0]


X4 = np.array([1.0, 2.0, -1.0, 0.5])
SEG4 = np.arange(4)


def permutation_shapley(f, x, m):  # type: ignore[no-untyped-def]
    """The definition: average marginal contribution over all orderings."""
    phi = np.zeros(m)
    perms = list(permutations(range(m)))
    for order in perms:
        keep = np.zeros(m, bool)
        prev = float(f(np.where(keep, x, 0.0)[None])[0])
        for i in order:
            keep[i] = True
            now = float(f(np.where(keep, x, 0.0)[None])[0])
            phi[i] += now - prev
            prev = now
    return phi / len(perms)


def test_all_coalitions() -> None:
    z = all_coalitions(4)
    assert z.shape == (16, 4) and len({tuple(r) for r in z}) == 16


def test_coalition_values_segments() -> None:
    v = coalition_values(
        lambda a: a.sum(1), np.ones(4), np.array([0, 0, 1, 1]), all_coalitions(2), baseline=0.5
    )
    assert np.allclose(v, [2.0, 3.0, 3.0, 4.0])


def test_exact_shapley_matches_definition() -> None:
    s = exact_shapley(f4, X4, SEG4)
    assert np.allclose(s.values, permutation_shapley(f4, X4, 4))
    assert abs(s.values.sum() - (f4(X4[None])[0] - s.base_value)) < 1e-10


def test_kernel_shap_exact_on_four_features() -> None:
    exact = exact_shapley(f4, X4, SEG4)
    assert np.allclose(kernel_shap(f4, X4, SEG4).values, exact.values)
    sampled = kernel_shap(f4, X4, SEG4, n_samples=400, seed=0)
    assert abs(sampled.values.sum() - exact.values.sum()) < 1e-10
    assert np.allclose(sampled.values, exact.values, atol=0.3)


def test_kernel_shap_error() -> None:
    with pytest.raises(ValueError, match="2 features"):
        kernel_shap(f4, X4, np.zeros(4, dtype=int))


def test_lime_linear_and_constant() -> None:
    fit = lime(lambda a: 3 * a[:, 0] - a[:, 2] + 1, np.ones(3), np.arange(3), ridge=0.0)
    assert np.allclose(fit.coef, [3.0, 0.0, -1.0]) and abs(fit.intercept - 1) < 1e-10
    assert abs(fit.score - 1.0) < 1e-10
    flat = lime(lambda a: np.zeros(len(a)), np.ones(3), np.arange(3))
    assert flat.score == 1.0


def test_score_function() -> None:
    lin = nn.Linear(2, 3, rng=0)
    x = np.array([[1.0, -1.0]])
    logits = x @ lin.weight.data + lin.bias.data
    assert np.allclose(score_function(lin, 2)(x), logits[:, 2])
    p = np.exp(logits) / np.exp(logits).sum()
    assert np.allclose(score_function(lin, 2, prob=True)(x), p[:, 2])
