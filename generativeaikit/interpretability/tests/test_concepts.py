"""Tests for TCAV."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    concept_activation_vector,
    directional_derivatives,
    tcav,
    tcav_score,
)


def head(h: nn.Tensor) -> nn.Tensor:
    """Logit 0 is ``h_0``, logit 1 is ``-h_0``: linear with a known gradient."""
    W = nn.Tensor(np.array([[1.0, -1.0], [0.0, 0.0]]))
    return h @ W


def test_cav_direction() -> None:
    rng = np.random.default_rng(0)
    v = concept_activation_vector(rng.normal(size=(50, 2)) + [0, 4], rng.normal(size=(50, 2)))
    assert abs(np.linalg.norm(v) - 1) < 1e-10 and v[1] > 0.95


def test_directional_derivative_and_score() -> None:
    acts = np.ones((5, 2))
    assert np.allclose(directional_derivatives(head, acts, 0, np.array([1.0, 0.0])), 1.0)
    assert tcav_score(head, acts, 0, np.array([1.0, 0.0])) == 1.0
    assert tcav_score(head, acts, 1, np.array([1.0, 0.0])) == 0.0


def test_tcav() -> None:
    rng = np.random.default_rng(1)
    acts = rng.normal(size=(10, 2))
    concept = rng.normal(size=(40, 2)) + [3, 0]
    randoms = [rng.normal(size=(40, 2)) for _ in range(3)]
    res = tcav(head, acts, 0, concept, randoms)
    assert np.all(res.scores == 1.0) and res.null.shape == (3,)
    with pytest.raises(ValueError, match="two random"):
        tcav(head, acts, 0, concept, randoms[:1])
