"""Multiplication without steps, and the information in single digits."""

import numpy as np
import pytest

from generativeaikit.reasoning.systems import compositionality as C


def test_problems_and_split():
    assert C.multiplications(1, 1)[0] == "0*0=" and len(C.multiplications(2, 2)) == 8100
    train, test = C.multiplication_split([(1, 1), (2, 1)], held_out=0.25, seed=0)
    for size, total in (((1, 1), 100), ((2, 1), 900)):
        assert len(test[size]) == total // 4
        assert set(train[size]) | set(test[size]) == set(C.multiplications(*size))


def test_training_reduces_to_known_digits():
    model = C.train_multiplication({(1, 1): ("2*3=", "3*4=")}, steps=60, seed=0)
    acc = C.digit_accuracy(model, ["2*3=", "3*4="])
    assert all(np.isclose(v, 1.0, rtol=1e-6) for v in acc.values())


def test_information_gain():
    pairs = [(a, b) for a in range(10) for b in range(10)]
    last = [a * b % 10 for a, b in pairs]
    assert np.isclose(C.relative_information_gain(pairs, last), 1.0, rtol=1e-6)
    some = C.relative_information_gain([a for a, _ in pairs], last)
    assert 0 < some < 1
    with pytest.raises(ValueError, match="equal length"):
        C.relative_information_gain([1], [1, 2])
    with pytest.raises(ValueError, match="constant"):
        C.relative_information_gain([1, 2], [3, 3])
