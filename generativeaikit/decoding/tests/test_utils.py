"""Helpers: softmax, the chi-square tail and TinyGPT internals."""

import math

import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.decoding.utils import (
    as_rng,
    chi2_sf,
    hidden_states,
    log_softmax,
    shakespeare_ids,
    softmax,
    train_char_gpt,
    unembed,
)


def test_as_rng_passes_generators_through():
    g = np.random.default_rng(1)
    assert as_rng(g) is g
    assert as_rng(5).integers(100) == np.random.default_rng(5).integers(100)
    with pytest.raises((TypeError, ValueError)):
        as_rng(-1)


def test_log_softmax_normalises_and_keeps_minus_inf():
    out = log_softmax(np.array([[1.0, 2.0, -np.inf]]))
    assert np.allclose(np.exp(out).sum(), 1) and out[0, 2] == -np.inf
    assert np.allclose(softmax(np.array([0.0, 0.0])), [0.5, 0.5])
    with pytest.raises(ValueError):
        log_softmax(np.array([-np.inf, -np.inf]))


@pytest.mark.parametrize("x", [0.01, 0.5, 2.0, 7.5, 30.0, 200.0])
def test_chi2_sf_matches_closed_forms(x):
    assert abs(chi2_sf(x, 2) - math.exp(-x / 2)) < 1e-10
    assert abs(chi2_sf(x, 1) - math.erfc(math.sqrt(x / 2))) < 1e-10
    # dof 4: Q(2, z) = exp(-z) (1 + z)
    assert abs(chi2_sf(x, 4) - math.exp(-x / 2) * (1 + x / 2)) < 1e-10


def test_chi2_sf_edges():
    assert chi2_sf(0.0, 3) == 1.0
    assert chi2_sf(-1.0, 3) == 1.0
    with pytest.raises(ValueError):
        chi2_sf(1.0, 0)


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("positions", ["learned", "sinusoidal"])
def test_hidden_states_times_unembedding_are_the_logits(tie, positions):
    model = neural.TinyGPT(7, 8, 2, 2, 6, seed=1, positions=positions, tie_weights=tie)
    ids = np.array([[1, 2, 3, 4], [6, 5, 0, 0]])
    with neural.no_grad():
        want = model(ids).data
    h = hidden_states(model, ids)
    assert h.shape == (2, 4, 8)
    assert np.allclose(h @ unembed(model), want)
    with pytest.raises(ValueError):
        hidden_states(model, ids[0])


def test_shakespeare_ids_vocabulary():
    tok, train, val = shakespeare_ids()
    assert tok.vocab_size == 84
    assert train.max() < 84 and len(val) < len(train)


def test_train_char_gpt_lowers_the_loss():
    ids = np.tile(np.arange(5), 40)
    model = train_char_gpt(ids, 5, 60, d_model=8, n_layers=1, n_heads=2, context=8, batch=4)
    assert not model.training
    x = ids[None, :8]
    with neural.no_grad():
        loss = model.loss(x, ids[None, 1:9]).item()
    assert loss < math.log(5)
