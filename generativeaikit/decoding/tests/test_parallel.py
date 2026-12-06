"""Blockwise parallel decoding and Medusa heads: both must equal greedy decoding."""

import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.decoding import (
    GPTLM,
    LookaheadTable,
    MedusaHeads,
    blockwise_parallel_decode,
    fit_lookahead,
    generate,
    medusa_decode,
    random_markov_lm,
    train_medusa,
)


def _greedy(lm, prompt, steps):
    return generate(lm, prompt, steps, temperature=0).tokens.tolist()


def test_bad_proposals_still_give_greedy():
    lm = random_markov_lm(5, seed=3, concentration=0.3)
    res = blockwise_parallel_decode(lm, lambda p: np.array([4, 4, 4]), np.array([0]), 12)
    assert res.tokens.tolist() == _greedy(lm, np.array([0]), 12)
    assert res.accepted.min() >= 1 and res.accepted.max() <= 4


def test_an_oracle_proposer_accepts_k_plus_one():
    lm = random_markov_lm(5, seed=3, concentration=0.3)

    def oracle(prefix):
        return generate(lm, prefix, 3, temperature=0).tokens

    res = blockwise_parallel_decode(lm, oracle, np.array([0]), 12)
    assert res.tokens.tolist() == _greedy(lm, np.array([0]), 12)
    assert res.accepted.tolist() == [4, 4, 4]
    assert res.n_calls == 3 and res.mean_accepted == 4.0


def test_fit_lookahead_counts():
    ids = np.array([0, 1, 2] * 10)
    heads = fit_lookahead(ids, 3, k=3, order=2)
    assert heads.n_heads == 3
    assert heads(np.array([0, 1])).tolist() == [2, 0, 1]
    assert heads(np.array([1])).tolist() == [0, 0, 0]  # shorter than order
    lm = random_markov_lm(3, seed=0)
    res = blockwise_parallel_decode(lm, heads, np.array([0, 1]), 9)
    assert res.tokens.tolist() == _greedy(lm, np.array([0, 1]), 9)


def test_fit_lookahead_edges():
    short = fit_lookahead(np.array([0, 1, 1]), 2, k=3, order=1)
    assert short.table[0].tolist() == [1, 1] and short.table[2].tolist() == [0, 0]
    assert isinstance(short, LookaheadTable)
    with pytest.raises(ValueError, match="too large"):
        fit_lookahead(np.array([0, 1]), 2**11, k=1, order=2)


def _tiny():
    model = neural.TinyGPT(vocab=6, d_model=16, n_layers=1, n_heads=2, context=24, seed=1)
    return model, MedusaHeads(model, k=2, seed=0)


def test_medusa_equals_greedy_and_heads_start_as_the_base_head():
    model, heads = _tiny()
    assert heads.n_heads == 2 and heads.num_parameters() < 25_000
    prompt = np.array([1, 2, 3])
    res = medusa_decode(model, heads, prompt, 10, top=2)
    assert res.tokens.tolist() == _greedy(GPTLM(model), prompt, 10)
    assert res.accepted.min() >= 1 and res.accepted.sum() >= 10


def test_train_medusa_lowers_the_loss_and_keeps_greedy():
    model, heads = _tiny()
    ids = np.array([0, 1, 2, 3, 4, 5] * 20)
    out = train_medusa(model, heads, ids, 40, batch=4, lr=1e-2, seed=0)
    assert out.losses[-1] < out.losses[0]
    prompt = np.array([0, 1])
    res = medusa_decode(model, heads, prompt, 12, top=1)
    assert res.tokens.tolist() == _greedy(GPTLM(model), prompt, 12)


def test_medusa_errors():
    model, heads = _tiny()
    with pytest.raises(ValueError, match="training window"):
        train_medusa(model, heads, np.arange(6), 1)
    with pytest.raises(ValueError, match="non-empty prompt"):
        medusa_decode(model, heads, np.array([], dtype=np.int64), 3)
    with pytest.raises(ValueError, match="non-empty prompt"):
        medusa_decode(model, heads, np.array([0]), 22)
