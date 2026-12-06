import numpy as np
import pytest

from generativeaikit import datasets as ds
from generativeaikit.multimodal.systems.rvq import fit_rvq, frames, rvq_decode, rvq_encode, snr_db


def _tone_frames():
    freqs = np.random.default_rng(0).uniform(200, 1500, 6)
    return frames(ds.tones(freqs, seconds=0.05).waves, 8)


def test_error_never_grows_with_stages():
    x = _tone_frames()
    q = fit_rvq(x, 4, 8)
    codes = rvq_encode(q, x)
    err = [((x - rvq_decode(q, codes, s)) ** 2).sum() for s in range(5)]
    assert all(b <= a + 1e-10 for a, b in zip(err, err[1:], strict=False))
    assert err[4] < 0.25 * err[0]
    assert snr_db(x, rvq_decode(q, codes)) > 5
    assert q.stages == 4 and abs(q.bits_per_frame - 12) < 1e-10


def test_exact_when_codebook_covers_distinct_frames():
    x = np.repeat(np.eye(3), 5, axis=0)
    q = fit_rvq(x, 1, 3)
    assert snr_db(x, rvq_decode(q, rvq_encode(q, x))) == float("inf")


def test_errors():
    q = fit_rvq(np.zeros((4, 2)), 1, 2)
    with pytest.raises(ValueError, match="exceeds"):
        rvq_decode(q, np.zeros((4, 1), dtype=np.int64), stages=2)
    with pytest.raises(ValueError):
        fit_rvq(np.zeros((4, 2)), 0, 2)
    with pytest.raises(ValueError):
        frames(np.zeros(4), 2)
