"""Levenshtein distance and word error rate."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from generativeaikit import evaluation as ev

short = st.text(alphabet="abc", max_size=6)


def test_kitten_sitting_needs_three_edits():
    al = ev.levenshtein("kitten", "sitting")
    assert al.distance == 3
    assert (al.substitutions, al.deletions, al.insertions) == (2, 0, 1)


def test_empty_sequences():
    assert ev.levenshtein("", "abc").insertions == 3
    assert ev.levenshtein("abc", "").deletions == 3
    assert ev.levenshtein("", "").operations == ()


@given(short, short)
def test_operations_are_consistent(a, b):
    al = ev.levenshtein(a, b)
    ops = al.operations
    assert al.distance == al.substitutions + al.deletions + al.insertions
    assert len(a) == ops.count("=") + ops.count("S") + ops.count("D")
    assert len(b) == ops.count("=") + ops.count("S") + ops.count("I")
    assert al.distance >= abs(len(a) - len(b))
    assert al.distance == ev.levenshtein(b, a).distance


@given(short, short, short)
def test_triangle_inequality(a, b, c):
    d = lambda x, y: ev.levenshtein(x, y).distance  # noqa: E731
    assert d(a, c) <= d(a, b) + d(b, c)


def test_word_error_rate_over_a_corpus():
    wer = ev.word_error_rate(["the cat sat", "on the mat"], ["the cat sat down", "on mat"])
    assert (wer.errors, wer.reference_length, wer.insertions, wer.deletions) == (2, 6, 1, 1)
    assert abs(wer.rate - 2 / 6) < 1e-12


def test_character_error_rate():
    cer = ev.character_error_rate(["kitten"], ["sitting"])
    assert abs(cer.rate - 0.5) < 1e-12 and cer.substitutions == 2


def test_error_rate_validation():
    with pytest.raises(ValueError, match="same number"):
        ev.word_error_rate(["a"], [])
    with pytest.raises(ValueError, match="empty"):
        ev.word_error_rate([""], ["a"])
