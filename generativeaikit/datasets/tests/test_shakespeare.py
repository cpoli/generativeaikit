import pytest

from generativeaikit.datasets import shakespeare
from generativeaikit.datasets.shakespeare import VAL_FRACTION


def test_splits_concatenate_to_the_corpus_and_cut_at_a_line_break():
    train, val = shakespeare("train"), shakespeare("val")
    assert train.endswith("\n")
    assert train.startswith("THE TRAGEDY OF JULIUS CAESAR")
    assert "And Robin shall restore amends." in val
    total = len(train) + len(val)
    assert 900_000 < total < 1_100_000
    assert abs(len(val) / total - VAL_FRACTION) < 1e-3


def test_default_split_is_train():
    assert shakespeare() == shakespeare("train")


def test_no_gutenberg_boilerplate():
    text = shakespeare("train") + shakespeare("val")
    assert "Gutenberg" not in text
    assert "\r" not in text


@pytest.mark.parametrize("split", ["test", "TRAIN", ""])
def test_unknown_split_is_rejected(split):
    with pytest.raises(ValueError, match="split must be"):
        shakespeare(split)
