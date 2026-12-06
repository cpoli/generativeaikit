"""Green-list watermark: detection, z-scores and the false positive rate."""

import math

import numpy as np
import pytest

from generativeaikit.decoding import (
    detect_watermark,
    false_positive_rate,
    generate,
    green_list,
    random_markov_lm,
    watermark_processor,
)


def test_green_list_is_keyed_and_sized():
    a = green_list(3, 20, key=5, gamma=0.25)
    assert a.sum() == 5
    assert np.array_equal(a, green_list(3, 20, key=5, gamma=0.25))
    assert not np.array_equal(a, green_list(4, 20, key=5, gamma=0.25))
    with pytest.raises(ValueError, match="round"):
        green_list(0, 10, key=0, gamma=0.01)


def test_processor_adds_delta_to_the_green_list():
    proc = watermark_processor(10, key=1, gamma=0.5, delta=3.0)
    zeros = np.zeros(10)
    first = proc(np.array([4]), np.array([], dtype=np.int64), zeros)
    assert np.array_equal(first, 3.0 * green_list(4, 10, 1))
    later = proc(np.array([4]), np.array([7]), zeros)
    assert np.array_equal(later, 3.0 * green_list(7, 10, 1))


def test_watermarked_text_is_detected():
    lm = random_markov_lm(40, seed=0, concentration=5.0)
    proc = watermark_processor(40, key=9, gamma=0.5, delta=4.0)
    g = generate(lm, np.array([1]), 200, rng=0, processors=[proc])
    det = detect_watermark(g.tokens, 40, key=9, prev=1)
    assert det.scored == 200 and det.detected
    assert det.z_score > 8
    # the wrong key sees an ordinary text
    assert not detect_watermark(g.tokens, 40, key=10, prev=1).detected


def test_z_score_by_hand():
    tokens = np.array([0, 1, 2, 3])
    det = detect_watermark(tokens, 8, key=2, gamma=0.5)
    green = sum(bool(green_list(a, 8, 2)[b]) for a, b in zip(range(3), range(1, 4), strict=True))
    assert det.green == green and det.scored == 3
    assert abs(det.z_score - (green - 1.5) / math.sqrt(0.75)) < 1e-12
    with pytest.raises(ValueError, match="scored"):
        detect_watermark(np.array([3]), 8, key=2)


def test_unique_scores_each_pair_once():
    tokens = np.array([0, 1, 0, 1, 0, 1])
    assert detect_watermark(tokens, 8, key=2).scored == 5
    det = detect_watermark(tokens, 8, key=2, unique=True)
    green = int(green_list(0, 8, 2)[1]) + int(green_list(1, 8, 2)[0])
    assert det.scored == 2 and det.green == green


def test_false_positive_rate_on_unwatermarked_text():
    rng = np.random.default_rng(0)
    z = [detect_watermark(rng.integers(0, 50, size=100), 50, key=3).z_score for _ in range(300)]
    fpr = np.mean(np.array(z) > 1.0)
    # P(Bin(99, 0.5) > 49.5 + 0.5 sqrt(99)) = P(Bin >= 55) = 0.1356
    assert abs(fpr - 0.1356) < 0.06
    assert abs(false_positive_rate(1.0) - 0.15865525393145707) < 1e-12
    assert abs(np.mean(z)) < 0.2 and abs(np.std(z) - 1) < 0.15
