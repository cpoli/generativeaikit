"""The code prior: an exact normalisation check, sampling frequencies and fit."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from generativeaikit.autoencoders.systems.prior import (
    code_log_likelihood,
    code_prior,
    sample_codes,
    train_code_prior,
)


def test_log_likelihood_normalises_over_every_sequence() -> None:
    prior = code_prior((3, 3), d_model=8, n_layers=1, n_heads=1, seed=0)
    every = np.array(list(itertools.product(range(3), repeat=3)))
    assert abs(np.exp(code_log_likelihood(prior, every)).sum() - 1.0) < 1e-10


def test_training_reaches_the_data_entropy_and_samples_match() -> None:
    # Two equally likely sequences: the best model has entropy log 2 nats per sequence.
    codes = np.array([[0, 1, 2], [3, 3, 0]] * 16)
    prior = code_prior((3, 4), seed=0)
    r = train_code_prior(prior, codes, 150, lr=1e-2)
    # Cross-entropy on the data is bounded below by its entropy (Gibbs' inequality).
    assert np.log(2) - 1e-10 <= r.nll < np.log(2) + 0.15
    assert r.losses[-10:].mean() < r.losses[:10].mean()
    draws = sample_codes(prior, 400, seed=1)
    first = (draws == [0, 1, 2]).all(axis=1).mean()
    second = (draws == [3, 3, 0]).all(axis=1).mean()
    exact = np.exp(code_log_likelihood(prior, codes[:2]))
    assert abs(first - exact[0]) < 0.07 and abs(second - exact[1]) < 0.07


def test_low_temperature_picks_the_mode() -> None:
    codes = np.array([[0, 1]] * 3 + [[2, 2]])
    prior = code_prior((2, 3), seed=0)
    train_code_prior(prior, codes, 100, lr=1e-2)
    assert np.all(sample_codes(prior, 20, temperature=1e-3, seed=0) == [0, 1])


def test_validation() -> None:
    prior = code_prior((2, 3), seed=0)
    with pytest.raises(ValueError, match="lie in"):
        code_log_likelihood(prior, np.array([[0, 3]]))
    with pytest.raises(ValueError, match="lie in"):
        code_log_likelihood(prior, np.array([[-1, 0]]))
    with pytest.raises(ValueError, match="codes"):
        code_log_likelihood(prior, np.zeros((1, 3), dtype=np.int64))
    assert code_log_likelihood(prior, np.zeros((0, 2), dtype=np.int64)).shape == (0,)
