"""Synthetic audio: pure tones and major or minor triads.

Waveforms are exact sums of sines, so a spectrogram, a codec or an audio
tokenizer can be checked against the frequencies that made them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["Audio", "Chords", "chords", "tones"]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

_TRIADS = np.array([[0, 4, 7], [0, 3, 7]])  # semitones above the root: major, minor
_ROOTS = (57, 69)  # MIDI A3 up to G#4


@dataclass(frozen=True)
class Audio:
    """Mono waveforms.

    Attributes
    ----------
    waves
        ``(k, samples)`` amplitudes.
    sr
        Sample rate in Hz.
    freqs
        ``(k,)`` frequency of each wave in Hz.
    """

    waves: FloatArray
    sr: int
    freqs: FloatArray


@dataclass(frozen=True)
class Chords:
    """Three-note chords, each the mean of three unit sines.

    Attributes
    ----------
    waves
        ``(n, samples)`` amplitudes in [-1, 1].
    freqs
        ``(n, 3)`` note frequencies in Hz, root first.
    root
        ``(n,)`` MIDI number of the root.
    quality
        ``(n,)`` 0 for major, 1 for minor.
    sr
        Sample rate in Hz.
    """

    waves: FloatArray
    freqs: FloatArray
    root: IntArray
    quality: IntArray
    sr: int


def _times(sr: int, seconds: float) -> FloatArray:
    _validation.integer(sr, "sr", 1)
    _validation.positive(seconds, "seconds")
    out: FloatArray = np.arange(round(sr * seconds)) / sr
    return out


def tones(
    freqs: FloatArray,
    sr: int = 8000,
    seconds: float = 1.0,
    noise: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> Audio:
    """Return one unit-amplitude sine ``sin(2 pi f t)`` per frequency.

    Parameters
    ----------
    freqs
        ``(k,)`` frequencies in Hz, from 0 up to the Nyquist frequency ``sr / 2``.
    sr
        Sample rate in Hz.
    seconds
        Duration.
    noise
        Standard deviation of added Gaussian noise.
    seed
        Seed of the noise.

    Returns
    -------
    Audio
        ``(k, round(sr * seconds))`` waveforms.

    Raises
    ------
    ValueError
        A frequency is negative or above the Nyquist frequency.

    References
    ----------
    Shannon, C. E. (1949). Communication in the presence of noise. Proceedings
    of the IRE 37(1).

    Examples
    --------
    >>> tones(np.array([1000.0]), sr=8000, seconds=0.001).waves.round(3).tolist()
    [[0.0, 0.707, 1.0, 0.707, 0.0, -0.707, -1.0, -0.707]]
    """
    _validation.array(freqs, "freqs", ndim=1, kind="iuf", finite=True)
    if (freqs < 0).any():
        raise ValueError("freqs must be non-negative")
    if (freqs > sr / 2).any():
        raise ValueError(f"freqs must be at most the Nyquist frequency sr / 2 = {sr / 2}")
    if noise != 0:
        _validation.positive(noise, "noise")
    _validation.seed(seed)
    t = _times(sr, seconds)
    waves = np.sin(2 * np.pi * freqs[:, None] * t)
    waves = waves + noise * np.random.default_rng(seed).standard_normal(waves.shape)
    return Audio(waves=waves, sr=sr, freqs=freqs.astype(np.float64))


def chords(n: int, sr: int = 8000, seconds: float = 0.5, seed: int = 0) -> Chords:
    """Sample ``n`` random major or minor triads in equal temperament.

    A root with MIDI number ``m`` has frequency ``440 * 2**((m - 69) / 12)``;
    the major triad adds 4 and 7 semitones, the minor 3 and 7.

    Parameters
    ----------
    n
        Number of chords.
    sr
        Sample rate in Hz.
    seconds
        Duration.
    seed
        Random seed.

    Returns
    -------
    Chords
        Waveforms, frequencies, roots and qualities.

    References
    ----------
    Helmholtz, H. von (1863). On the sensations of tone as a physiological
    basis for the theory of music.

    Examples
    --------
    >>> c = chords(1, seed=0)
    >>> int(c.root[0]), int(c.quality[0]), c.freqs[0].round(1).tolist()
    (67, 1, [392.0, 466.2, 587.3])
    """
    _validation.integer(n, "n", 1)
    _validation.seed(seed)
    t = _times(sr, seconds)
    rng = np.random.default_rng(seed)
    root = rng.integers(*_ROOTS, size=n)
    quality = rng.integers(0, 2, size=n)
    midi = root[:, None] + _TRIADS[quality]
    freqs = 440.0 * 2.0 ** ((midi - 69) / 12)
    waves = np.sin(2 * np.pi * freqs[:, :, None] * t).mean(1)
    return Chords(
        waves=waves,
        freqs=freqs,
        root=root.astype(np.int64),
        quality=quality.astype(np.int64),
        sr=sr,
    )
