"""Synthetic sequence tasks for long-range dependencies."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.recurrent.utils.checks import FloatArray

IntArray = npt.NDArray[np.int64]


def latch_task(n: int, length: int, seed: int) -> tuple[IntArray, IntArray]:
    """The latch problem of Bengio, Simard and Frasconi (1994): remember the first symbol.

    Each row starts with a bit (token ``0`` or ``1``) followed by ``length - 1`` noise
    tokens drawn from ``{2, 3}``; the target is the first bit, so the information must
    survive ``length - 1`` steps.

    Parameters
    ----------
    n
        Number of sequences.
    length
        Tokens per sequence, at least 1.
    seed
        Seed of the bits and the noise.

    Returns
    -------
    tuple
        ``(n, length)`` tokens over a vocabulary of 4 and ``(n,)`` targets in ``{0, 1}``.

    Examples
    --------
    >>> x, y = latch_task(3, 5, seed=0)
    >>> bool(np.all(x[:, 0] == y) and np.all(x[:, 1:] >= 2))
    True
    """
    _validation.integer(n, "n", 1)
    _validation.integer(length, "length", 1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    x = np.concatenate([y[:, None], rng.integers(2, 4, size=(n, length - 1))], axis=1)
    return x.astype(np.int64), y.astype(np.int64)


def latch_stream(n: int, segments: int, gap: int, seed: int) -> tuple[IntArray, IntArray]:
    """Latch problems joined end to end, with nothing to mark where a network should reset.

    Each segment is a bit (token ``0`` or ``1``), ``gap`` noise tokens from ``{2, 3}`` and a
    query (token ``4``), at which the target is that segment's bit.

    Parameters
    ----------
    n
        Number of streams.
    segments
        Latch problems per stream.
    gap
        Noise tokens between a bit and its query, at least 0.
    seed
        Seed of the bits and the noise.

    Returns
    -------
    tuple
        ``(n, segments * (gap + 2))`` tokens over a vocabulary of 5, and targets of the same
        shape: the bit at every query and ``-1`` elsewhere.

    Examples
    --------
    >>> x, y = latch_stream(1, 2, 1, seed=0)
    >>> bool(np.all(x[0, [0, 3]] == y[0, [2, 5]])), int(np.sum(y >= 0))
    (True, 2)
    """
    _validation.integer(n, "n", 1)
    _validation.integer(segments, "segments", 1)
    _validation.integer(gap, "gap", 0)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(n, segments))
    x = np.full((n, segments, gap + 2), 4, dtype=np.int64)
    x[:, :, 0] = bits
    x[:, :, 1:-1] = rng.integers(2, 4, size=(n, segments, gap))
    y = np.full_like(x, -1)
    y[:, :, -1] = bits
    return x.reshape(n, -1), y.reshape(n, -1)


def neighbour_sum(n: int, length: int, seed: int) -> tuple[IntArray, IntArray]:
    """Random bits whose target at each step is the sum of the bits before and after it.

    Parameters
    ----------
    n
        Number of sequences.
    length
        Bits per sequence, at least 3.
    seed
        Seed of the bits.

    Returns
    -------
    tuple
        ``(n, length)`` bits and ``(n, length)`` targets in ``{0, 1, 2}``, with ``-1`` at the
        two ends, where a neighbour is missing.

    Examples
    --------
    >>> x, y = neighbour_sum(1, 5, seed=0)
    >>> bool(y[0, 2] == x[0, 1] + x[0, 3]), int(y[0, 0])
    (True, -1)
    """
    _validation.integer(n, "n", 1)
    _validation.integer(length, "length", 3)
    _validation.seed(seed)
    x = np.random.default_rng(seed).integers(0, 2, size=(n, length))
    y = np.full_like(x, -1)
    y[:, 1:-1] = x[:, :-2] + x[:, 2:]
    return x.astype(np.int64), y.astype(np.int64)


def adding_problem(n: int, length: int, seed: int) -> tuple[FloatArray, FloatArray]:
    """The adding problem of Hochreiter and Schmidhuber (1997): sum two marked numbers.

    Each step carries a number drawn uniformly from ``[0, 1]`` and a marker. One marker is set
    in each half of the sequence, and the target is the sum of the two marked numbers. Always
    answering 1 gives a mean squared error of 1/6.

    Parameters
    ----------
    n
        Number of sequences.
    length
        Steps per sequence, at least 2.
    seed
        Seed of the numbers and the markers.

    Returns
    -------
    tuple
        ``(n, length, 2)`` inputs, number then marker, and ``(n,)`` targets in ``[0, 2]``.

    Examples
    --------
    >>> x, y = adding_problem(4, 10, seed=0)
    >>> bool(np.allclose(np.sum(x[:, :, 0] * x[:, :, 1], axis=1), y))
    True
    """
    _validation.integer(n, "n", 1)
    _validation.integer(length, "length", 2)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    values, marks = rng.random((n, length)), np.zeros((n, length))
    rows = np.arange(n)
    marks[rows, rng.integers(0, length // 2, size=n)] = 1.0
    marks[rows, rng.integers(length // 2, length, size=n)] = 1.0
    return np.stack([values, marks], axis=2), np.sum(values * marks, axis=1)


def mackey_glass(length: int, delay: float = 17.0, seed: int = 0) -> FloatArray:
    """The Mackey-Glass series, a standard test of chaotic prediction.

    .. math::

        \\dot x(t) = \\frac{0.2\\, x(t - \\tau)}{1 + x(t - \\tau)^{10}} - 0.1\\, x(t),

    integrated by Euler steps of 0.1 and sampled once per unit of time, after 200 units of
    warm-up. It is chaotic for delays above about 16.8.

    Parameters
    ----------
    length
        Number of samples.
    delay
        The delay :math:`\\tau`, in units of time; rounded to a multiple of 0.1.
    seed
        Seed of the starting value.

    Returns
    -------
    numpy.ndarray
        ``(length,)`` samples, between about 0.2 and 1.4 at the default delay.

    Examples
    --------
    >>> mackey_glass(100).shape
    (100,)
    """
    _validation.integer(length, "length", 1)
    _validation.positive(delay, "delay")
    _validation.seed(seed)
    lag = max(1, round(delay * 10))
    steps = 10 * (length + 200)
    x = np.empty(lag + steps)
    x[: lag + 1] = np.random.default_rng(seed).uniform(0.8, 1.2)
    for t in range(lag, lag + steps - 1):
        past = x[t - lag]
        x[t + 1] = x[t] + 0.1 * (0.2 * past / (1.0 + past**10) - 0.1 * x[t])
    return x[lag + 2000 :: 10]
