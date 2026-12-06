"""The sentence VAE: invariants, and posterior collapse with and without the remedies."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.autoencoders.systems.text_vae import TextVAE, train_text_vae
from generativeaikit.autoencoders.utils.data import topic_sentences

_DATA = topic_sentences(512, seed=0)


def test_kl_collapses_without_annealing() -> None:
    model = TextVAE(len(_DATA.vocab), rng=0)
    r = train_text_vae(model, _DATA.tokens, 150, lr=1e-2)
    assert r.kl[-20:].mean() < 0.5
    assert np.all(r.beta == 1.0)


def test_zero_kl_weight_and_word_dropout_keep_the_code() -> None:
    model = TextVAE(len(_DATA.vocab), rng=0)
    r = train_text_vae(model, _DATA.tokens, 150, lr=1e-2, warmup=10**6, word_dropout=0.5)
    # Without the KL pressure the code carries far more than the log 4 nats of the topic.
    assert r.kl[-20:].mean() > 5 * np.log(4)
    assert r.beta[-1] < 1e-3


def test_padding_and_normalisation_invariants() -> None:
    model = TextVAE(len(_DATA.vocab), rng=0)
    tokens = _DATA.tokens[:4]
    padded = np.concatenate([tokens, np.zeros((4, 3), dtype=np.int64)], axis=1)
    with nn.no_grad():
        mean = model.encode(tokens)[0]
        assert np.allclose(mean.data, model.encode(padded)[0].data)
        logp = model.decode_log_probs(mean, tokens[:, :-1]).data
        rec, kl = model.terms(tokens, np.zeros((4, 4)))  # eps = 0 puts z at the mean
    assert np.allclose(np.exp(logp).sum(axis=-1), 1.0)
    targets = tokens[:, 1:]
    picked = np.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    assert np.allclose(rec.data, np.where(targets > 0, picked, 0.0).sum(axis=1))
    assert np.all(rec.data < 0) and np.all(kl.data >= 0)


def test_greedy_decoding_stops_after_the_end_symbol() -> None:
    model = TextVAE(len(_DATA.vocab), rng=0)
    train_text_vae(model, _DATA.tokens, 60, lr=2e-2)
    out = model.greedy(np.zeros((3, 4)), 8)
    assert out.shape == (3, 8)
    for row in out:
        ends = np.flatnonzero(row == 2)
        if len(ends):
            assert np.all(row[ends[0] + 1 :] == 0)


def test_validation() -> None:
    with pytest.raises(ValueError, match="word_dropout"):
        train_text_vae(TextVAE(5, rng=0), _DATA.tokens, 1, word_dropout=2.0)
