"""Tests for the grokking progress measures."""

import numpy as np
import pytest

from generativeaikit.interpretability import (
    ModularMLP,
    all_pairs,
    excluded_logits,
    fourier_basis,
    fourier_norms,
    frequency_directions,
    key_frequencies,
    logit_table,
    restricted_logits,
    table_loss,
    train_grokking,
)


def test_fourier_basis() -> None:
    B = fourier_basis(5)
    assert np.allclose(B @ B.T, np.eye(5))
    with pytest.raises(ValueError, match="odd"):
        fourier_basis(6)


def test_key_frequencies_of_planted_embedding() -> None:
    x = np.arange(11)
    E = np.stack([np.cos(2 * np.pi * 3 * x / 11), 0.5 * np.sin(2 * np.pi * 5 * x / 11)], axis=1)
    assert key_frequencies(E, 2).tolist() == [3, 5]
    n = fourier_norms(E)
    assert abs((n**2).sum() - (E**2).sum()) < 1e-10  # Parseval, no mean component


def test_restricted_and_excluded() -> None:
    p, freqs = 7, np.array([2])
    s = all_pairs(p).sum(axis=1)
    c = np.arange(p)
    L = np.cos(2 * np.pi * 2 * (s[:, None] - c[None]) / p)  # the Fourier algorithm itself
    assert np.allclose(restricted_logits(L, freqs), L + L.mean(0))
    assert np.allclose(excluded_logits(L, freqs), 0.0)
    D = frequency_directions(p, np.array([1, 3]))
    assert np.allclose(D @ D.T, np.eye(4))


def test_table_loss() -> None:
    p = 5
    L = np.zeros((p * p, p))
    assert abs(table_loss(L) - np.log(p)) < 1e-10
    L[np.arange(p * p), all_pairs(p).sum(1) % p] = 50.0
    assert table_loss(L, np.array([0, 3])) < 1e-10


def test_model_and_training() -> None:
    m = ModularMLP(5, 4, 8, seed=0)
    assert logit_table(m).shape == (25, 5)
    run = train_grokking(
        p=7,
        d_embed=8,
        hidden=32,
        train_fraction=0.7,
        steps=150,
        lr=3e-2,
        weight_decay=0.1,
        log_every=50,
        n_key=2,
    )
    assert run.steps.tolist() == [0, 50, 100, 150]
    assert run.train_accuracy[-1] == 1.0 and run.train_loss[-1] < run.train_loss[0]
    assert run.key_frequencies.shape == (2,) and run.frequency_norms.shape == (4, 3)
