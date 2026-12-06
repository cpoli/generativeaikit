import numpy as np
import pytest

from generativeaikit import datasets as ds
from generativeaikit import neural as nn
from generativeaikit.multimodal.systems.wavenet import (
    WaveNet,
    _shift,
    mu_law_decode,
    mu_law_encode,
    receptive_field,
    train_wavenet,
)


def test_mu_law_round_trip_and_companding():
    q = np.arange(256)
    assert np.array_equal(mu_law_encode(mu_law_decode(q)), q)
    x = np.linspace(-1, 1, 1001)
    assert np.max(np.abs(mu_law_decode(mu_law_encode(x)) - x)) < 0.05
    # closed form: small amplitudes get finer bins than large ones
    fine = np.diff(mu_law_decode(np.array([127, 128])))[0]
    coarse = np.diff(mu_law_decode(np.array([254, 255])))[0]
    assert fine < coarse / 50
    with pytest.raises(ValueError):
        mu_law_encode(x, 1)


def test_shift_beyond_length_is_zero():
    x = nn.Tensor(np.ones((1, 3, 2)))
    assert np.array_equal(_shift(x, 5).data, np.zeros((1, 3, 2)))
    assert np.array_equal(_shift(x, 1).data[0, :, 0], [0, 1, 1])


def test_causal_and_receptive_field():
    dil = (1, 2, 4)
    m = WaveNet(levels=8, channels=4, dilations=dil, seed=1)
    rng = np.random.default_rng(0)
    q = rng.integers(0, 8, (1, 20))
    base = m(q).data
    q2 = q.copy()
    q2[0, 12] = (q2[0, 12] + 1) % 8
    diff = np.abs(m(q2).data - base).max(axis=-1)[0]
    changed = np.nonzero(diff > 1e-12)[0]
    # outputs before 12 never change; outputs see exactly receptive_field samples back
    assert changed.min() == 12
    assert changed.max() == 12 + receptive_field(dil) - 1


def test_conditioning_and_learning():
    waves = ds.tones(np.array([500.0, 1000.0]), sr=8000, seconds=0.1).waves
    q = mu_law_encode(0.9 * waves, 16)
    m = WaveNet(levels=16, channels=8, dilations=(1, 2, 4), n_classes=2, seed=0)
    with pytest.raises(ValueError, match="labels"):
        m(q)
    res = train_wavenet(m, q, np.array([0, 1]), steps=60, window=32, batch=8, lr=2e-2)
    assert res.losses[-5:].mean() < 0.5 * np.log(16)
    out = m.generate(q[:, :8], steps=4, labels=np.array([0, 1]), temperature=0.0)
    assert out.shape == (2, 12)
    with pytest.raises(ValueError):
        m.generate(q[:, :8], 0, labels=np.array([0, 1]))


def test_unconditioned_training():
    q = mu_law_encode(ds.tones(np.array([1000.0]), seconds=0.05).waves, 8)
    m = WaveNet(levels=8, channels=4, dilations=(1, 2), seed=0)
    res = train_wavenet(m, q, steps=5, window=16, batch=4)
    assert len(res.losses) == 5
