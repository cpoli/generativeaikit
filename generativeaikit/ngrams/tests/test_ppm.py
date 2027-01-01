"""PPM code lengths: hand-computed values and a proper predictive distribution."""

import numpy as np
import pytest

from generativeaikit import ngrams as ng


@pytest.mark.parametrize("escape", ["A", "C"])
def test_predictions_sum_to_one(escape):
    text = [0, 1, 2, 0, 1, 1, 0, 2, 0, 1]  # symbol 3 is never seen, so no mass is stranded
    last = [ng.ppm_code_lengths(np.array([*text, s]), 4, 3, escape)[-1] for s in range(4)]
    assert np.isclose(np.sum(2.0 ** -np.array(last)), 1.0, rtol=1e-6)


def test_escape_methods_by_hand():
    # Unigram counts {0: 2, 1: 1}; symbol 2 needs an escape, then is the only one left.
    ids = np.array([0, 0, 1, 2])
    assert np.isclose(ng.ppm_code_lengths(ids, 3, 1, "A")[-1], np.log2(4 / 1), rtol=1e-6)
    assert np.isclose(ng.ppm_code_lengths(ids, 3, 1, "C")[-1], np.log2(5 / 2), rtol=1e-6)


def test_context_with_every_symbol_excluded_is_skipped():
    # After "0 1" only 0 was seen, and after "1" only 0: the second escape is free.
    bits = ng.ppm_code_lengths(np.array([0, 1, 0, 1, 2]), 3, 3)
    # Escape 1/2 after "0 1"; then, without 0, the unigrams are {1: 2}: escape 1/3.
    assert np.isclose(bits[-1], np.log2(2) + np.log2(3), rtol=1e-6)


def test_rejects_bad_arguments():
    with pytest.raises(ValueError, match="escape"):
        ng.ppm_code_lengths(np.array([0]), 2, 1, "B")
    with pytest.raises(ValueError, match="ids"):
        ng.ppm_code_lengths(np.array([2]), 2, 1)
