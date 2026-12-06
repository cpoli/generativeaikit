"""Counting, lookup, perplexity and text helpers, checked against brute-force Python."""

from collections import Counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import ngrams as ng
from generativeaikit.ngrams.core.base import _find
from generativeaikit.ngrams.utils import text

streams = st.lists(st.integers(0, 3), min_size=0, max_size=30)


@settings(max_examples=40, deadline=None)
@given(streams, st.integers(1, 3))
def test_count_ngrams_matches_counter(ids, order):
    counts = ng.count_ngrams(np.array(ids, dtype=np.int64), order, 4)
    assert counts.order == order and counts.vocab_size == 4
    for n, table in enumerate(counts.tables, start=1):
        expected = Counter(tuple(ids[i : i + n]) for i in range(len(ids) - n + 1))
        rows = ng.decode_ngrams(table.keys, n, 4)
        got = {tuple(int(x) for x in r): int(c) for r, c in zip(rows, table.counts, strict=False)}
        assert got == dict(expected)
        assert table.total == sum(expected.values())


def test_counts_of_counts():
    table = ng.count_ngrams(np.array([0, 0, 0, 1, 1, 2]), 1, 3).tables[0]
    assert table.counts_of_counts(2).tolist() == [0, 1, 1]
    assert table.counts_of_counts(5).tolist() == [0, 1, 1, 1, 0, 0]


def test_windows_edge_cases():
    assert ng.windows(np.array([1, 2]), 0).shape == (3, 0)
    assert ng.windows(np.array([1, 2]), 3).shape == (0, 3)


def test_input_validation():
    with pytest.raises(ValueError, match="lie in"):
        ng.count_ngrams(np.array([0, 5]), 1, 3)
    with pytest.raises(ValueError, match="2\\*\\*62"):
        ng.count_ngrams(np.array([0]), 7, 1000)


def test_lookup_and_find_on_empty_tables():
    empty = ng.count_ngrams(np.array([], dtype=np.int64), 2, 3).tables[1]
    assert ng.lookup(empty, np.array([1, 2])).tolist() == [0, 0]
    idx, found = _find(empty.keys, np.array([4]))
    assert idx.tolist() == [0] and not found.any()
    stats = ng.context_stats(empty, 3)
    assert stats.keys.size == 0 and stats.totals.size == 0


def test_context_stats_against_brute_force():
    ids = [0, 1, 0, 1, 1, 2, 0, 1, 0, 2, 2, 2]
    table = ng.count_ngrams(np.array(ids), 2, 3).tables[1]
    stats = ng.context_stats(table, 3)
    pairs = Counter(zip(ids, ids[1:], strict=False))
    for h, total, types, n1, n2, n3 in zip(
        stats.keys, stats.totals, stats.types, stats.n1, stats.n2, stats.n3plus, strict=False
    ):
        cs = [c for (a, _), c in pairs.items() if a == h]
        assert (total, types) == (sum(cs), len(cs))
        assert (n1, n2, n3) == (cs.count(1), cs.count(2), sum(c >= 3 for c in cs))
    looked = ng.context_lookup(stats, np.array([0, 7]))
    assert looked[0].tolist() == [int(stats.totals[0]), 0]


def test_continuation_table():
    ids = [0, 2, 1, 2, 0, 2, 1, 1]
    table = ng.count_ngrams(np.array(ids), 2, 3).tables[1]
    cont = ng.continuation_table(table, 3)
    left = {w: {a for a, b in zip(ids, ids[1:], strict=False) if b == w} for w in set(ids[1:])}
    assert dict(zip(cont.keys.tolist(), cont.counts.tolist(), strict=False)) == {
        w: len(s) for w, s in left.items()
    }
    with pytest.raises(ValueError, match="order 2"):
        ng.continuation_table(ng.count_ngrams(np.array(ids), 1, 3).tables[0], 3)


def test_perplexity_of_uniform_and_ml_model():
    assert abs(ng.perplexity(ng.uniform(5), np.array([0, 3, 4])) - 5) < 1e-10
    ids = np.array([0, 1, 0, 1, 0, 1])
    # Add-k with tiny k is nearly the maximum-likelihood bigram, deterministic here.
    model = ng.additive(ids, 2, 2, k=1e-9)
    assert abs(ng.perplexity(model, ids) - 1) < 1e-6
    assert abs(ng.cross_entropy(ng.uniform(4), np.array([1, 2])) - 2) < 1e-10
    assert len(ng.log_probs(model, ids, start=3)) == 3
    with pytest.raises(ValueError, match="start"):
        ng.log_probs(model, ids, start=6)
    with pytest.raises(ValueError):
        ng.log_probs(model, ids, start=0)


def test_text_helpers():
    assert text.letters("A-b  C!") == "a b c"
    with pytest.raises(ValueError, match="letters"):
        text.encode_letters("A")
    assert text.words("Caesar’s ghost!") == ["caesar's", "ghost", "!"]
    vocab = text.build_vocabulary(["b", "a", "b", "<unk>", "c"], max_size=2)
    assert vocab.tokens == ("<unk>", "b") and len(vocab) == 2
    assert vocab.decode([1, 0]) == ["b", "<unk>"]
    assert vocab.encode(["b", "zzz"]).tolist() == [1, 0]
    assert text.encode_letters("z a").tolist() == [26, 0, 1]
    assert text.build_vocabulary(["x"]).tokens == ("<unk>", "x")
    with pytest.raises(ValueError, match="at least"):
        ng.Vocabulary(())
    with pytest.raises(ValueError, match="distinct"):
        ng.Vocabulary(("a", "a"))
