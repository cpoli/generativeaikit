"""Synthetic sequence tasks for long-range dependencies."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

IntArray = npt.NDArray[np.int64]


def latch_task(n: int, length: int, seed: int) -> tuple[IntArray, IntArray]:
    """The latch problem of Bengio, Simard and Frasconi (1994): remember the first symbol.

    Each row starts with a bit (token ``0`` or ``1``) followed by ``length - 1`` noise
    tokens drawn from ``{2, 3}``; the target is the first bit, so the information must
    survive ``length - 1`` steps.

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
