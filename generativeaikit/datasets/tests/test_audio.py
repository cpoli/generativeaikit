import numpy as np
import pytest

from generativeaikit.datasets import Audio, Chords, chords, tones


def test_tones_are_sinusoids_at_the_requested_frequencies():
    a = tones(np.array([220.0, 440.0]), sr=8000, seconds=0.5)
    assert isinstance(a, Audio)
    assert a.waves.shape == (2, 4000)
    t = np.arange(4000) / 8000
    assert np.allclose(a.waves[1], np.sin(2 * np.pi * 440 * t))
    spectrum = np.abs(np.fft.rfft(a.waves, axis=1))
    freqs = np.fft.rfftfreq(4000, 1 / 8000)
    assert np.allclose(freqs[spectrum.argmax(1)], [220, 440])


def test_tones_noise_is_seeded():
    f = np.array([300.0])
    a = tones(f, 8000, 0.1, noise=0.1, seed=0).waves
    assert np.array_equal(a, tones(f, 8000, 0.1, noise=0.1, seed=0).waves)
    assert not np.array_equal(a, tones(f, 8000, 0.1, noise=0.1, seed=1).waves)
    assert abs(np.std(a - tones(f, 8000, 0.1).waves) - 0.1) < 0.01


def test_tones_reject_frequencies_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        tones(np.array([5000.0]), sr=8000, seconds=0.1)
    with pytest.raises(ValueError):
        tones(np.array([-1.0]), sr=8000, seconds=0.1)


def test_chords_are_major_or_minor_triads():
    c = chords(50, sr=8000, seconds=0.25, seed=0)
    assert isinstance(c, Chords)
    assert c.waves.shape == (50, 2000)
    assert c.freqs.shape == (50, 3)
    assert set(c.quality.tolist()) == {0, 1}
    ratios = c.freqs / c.freqs[:, :1]
    semis = np.round(12 * np.log2(ratios)).astype(int)
    expected = np.where(c.quality[:, None] == 0, [0, 4, 7], [0, 3, 7])
    assert np.array_equal(semis, expected)
    assert np.allclose(c.freqs[:, 0], 440 * 2 ** ((c.root - 69) / 12))
    t = np.arange(2000) / 8000
    i = 0
    expected_wave = np.sin(2 * np.pi * c.freqs[i, :, None] * t).mean(0)
    assert np.allclose(c.waves[i], expected_wave)
    assert np.abs(c.waves).max() <= 1
