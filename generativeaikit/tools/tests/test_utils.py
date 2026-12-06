import numpy as np
import pytest

from generativeaikit.tools.core.base import Corpus
from generativeaikit.tools.utils import (
    as_rng,
    hash_embed,
    hidden_states,
    known_item_queries,
    shakespeare_ids,
    shakespeare_passages,
    train_char_gpt,
)


def test_as_rng_passes_generators_through():
    g = np.random.default_rng(3)
    assert as_rng(g) is g


def test_passages_drop_speaker_lines_and_respect_limits():
    full = shakespeare_passages(min_words=1)
    assert len(full) > len(shakespeare_passages())
    assert not any(t.isupper() and t.endswith(".") for t in full.texts[:50])
    assert len(shakespeare_passages("val", max_passages=5)) == 5


def test_known_item_queries_needs_long_enough_passages():
    q, t = known_item_queries(shakespeare_passages(max_passages=20), 3, 2, seed=1)
    assert len(q) == 3 and t.dtype == np.int64
    with pytest.raises(ValueError, match="distinct"):
        known_item_queries(Corpus(("a",), (("a",),)), 1, 2)


def test_hash_embed_is_unit_norm_and_zero_for_empty_text():
    v = hash_embed(["the king is dead", "", "the king"], dim=128)
    assert abs(np.linalg.norm(v[0]) - 1) < 1e-12
    assert not v[1].any()
    assert v[0] @ v[2] > 0.5


def test_char_gpt_hidden_states_reproduce_the_logits():
    tok, train, val = shakespeare_ids()
    assert len(train) > len(val) > 0
    model = train_char_gpt(train, tok.vocab_size, 2, d_model=16, n_layers=1, context=16)
    ids = train[None, :16].astype(np.int64)
    h = hidden_states(model, ids)
    assert h.shape == (1, 16, 16)
    logits = model(ids).data
    assert np.allclose(h @ model.tok.weight.data.T, logits)
