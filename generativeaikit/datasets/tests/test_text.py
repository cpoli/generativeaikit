import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from generativeaikit.datasets import Batch, CharTokenizer, batches


def test_tokenizer_vocabulary_is_sorted_unique_characters():
    tok = CharTokenizer.from_text("hello world")
    assert tok.chars == " dehlorw"
    assert tok.vocab_size == 8


@given(st.text(alphabet="abc \n!", min_size=0, max_size=50))
def test_encode_decode_round_trip(text):
    tok = CharTokenizer.from_text("abc \n!")
    ids = tok.encode(text)
    assert ids.dtype == np.int64
    assert ids.shape == (len(text),)
    assert tok.decode(ids) == text


def test_encode_ids_follow_vocabulary_order():
    tok = CharTokenizer("abc")
    assert tok.encode("cab").tolist() == [2, 0, 1]


def test_unknown_character_and_bad_ids_are_rejected():
    tok = CharTokenizer("ab")
    with pytest.raises(ValueError, match="not in the vocabulary"):
        tok.encode("abz")
    with pytest.raises(ValueError, match="ids must be in"):
        tok.decode(np.array([0, 2]))
    with pytest.raises(TypeError):
        tok.decode(np.array([0.0]))


@pytest.mark.parametrize("chars", ["", "aa", "ba"])
def test_vocabulary_must_be_sorted_unique_and_nonempty(chars):
    with pytest.raises(ValueError, match="chars"):
        CharTokenizer(chars)


def test_batches_are_shifted_windows_of_the_ids():
    ids = np.arange(100, dtype=np.int64) * 3
    for b in itertools.islice(batches(ids, context=8, batch=4, seed=0), 5):
        assert isinstance(b, Batch)
        assert b.x.shape == b.y.shape == (4, 8)
        assert np.array_equal(b.y[:, :-1], b.x[:, 1:])
        assert np.array_equal(b.y[:, -1] - b.x[:, -1], np.full(4, 3))
        assert (b.x % 3 == 0).all()


def test_batches_are_seeded_and_infinite():
    ids = np.arange(50, dtype=np.int64)
    first = [b.x for b in itertools.islice(batches(ids, 4, 2, seed=1), 200)]
    again = [b.x for b in itertools.islice(batches(ids, 4, 2, seed=1), 200)]
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    starts = np.concatenate([x[:, 0] for x in first])
    assert set(starts.tolist()) == set(range(50 - 4))  # every window start is reachable


def test_batches_reject_short_or_bad_input():
    with pytest.raises(ValueError, match="longer than context"):
        next(batches(np.arange(4, dtype=np.int64), 4, 1, seed=0))
    with pytest.raises(TypeError):
        next(batches(np.arange(10.0), 4, 1, seed=0))
    with pytest.raises(ValueError):
        next(batches(np.arange(10, dtype=np.int64), 0, 1, seed=0))


def test_different_seeds_give_different_batches():
    ids = np.arange(1000, dtype=np.int64)
    a = next(batches(ids, 8, 16, seed=1)).x
    b = next(batches(ids, 8, 16, seed=2)).x
    assert not np.array_equal(a, b)
