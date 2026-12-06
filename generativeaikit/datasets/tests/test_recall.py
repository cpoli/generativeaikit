import numpy as np
import pytest

from generativeaikit.datasets import RecallTask, SequenceTask, associative_recall, induction


def test_associative_recall_answer_is_the_value_after_the_queried_key():
    t = associative_recall(300, pairs=6, n_keys=20, n_values=10, seed=0)
    assert isinstance(t, RecallTask) and isinstance(t, SequenceTask)
    query_index = t.query_index
    assert t.tokens.shape == (300, 14)
    assert len(t.vocab) == 30
    keys, values = t.tokens[:, 0:12:2], t.tokens[:, 1:12:2]
    assert (keys < 20).all() and (values >= 20).all()
    for row in keys:
        assert len(set(row.tolist())) == 6  # distinct keys, so the answer is unique
    rows = np.arange(300)
    assert np.array_equal(t.tokens[:, 12], keys[rows, query_index])
    assert np.array_equal(t.tokens[:, 13], values[rows, query_index])
    assert t.mask[:, -1].all() and t.mask.sum() == 300
    assert set(query_index.tolist()) == set(range(6))


def test_associative_recall_can_fix_the_query_position():
    t = associative_recall(20, pairs=5, n_keys=8, n_values=4, seed=1, query_index=2)
    assert (t.query_index == 2).all()


@pytest.mark.parametrize(
    "kwargs",
    [dict(pairs=9, n_keys=8), dict(pairs=3, n_keys=8, query_index=3), dict(pairs=0, n_keys=8)],
)
def test_associative_recall_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        associative_recall(4, n_values=4, seed=0, **kwargs)


def test_induction_target_follows_the_earlier_occurrence_of_the_last_token():
    t = induction(300, length=20, vocab_size=16, seed=0)
    assert t.tokens.shape == (300, 21)
    assert t.mask[:, -1].all() and t.mask.sum() == 300
    for row in t.tokens:
        a, b = row[-2], row[-1]
        earlier = np.flatnonzero(row[:-2] == a)
        assert len(earlier) == 1  # [A] occurs once before the query
        assert row[earlier[0] + 1] == b
    assert t.tokens.max() < 16


def test_induction_rejects_too_small_vocab_or_length():
    with pytest.raises(ValueError):
        induction(4, length=3, vocab_size=8, seed=0)
    with pytest.raises(ValueError):
        induction(4, length=10, vocab_size=2, seed=0)
