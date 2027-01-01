"""Mamba-2's state space duality: one scalar-decay SSM, three equal algorithms.

Dao and Gu (2024) showed that :math:`h_t = a_t h_{t-1} + B_t^\\top x_t`,
:math:`y_t = C_t h_t` with a scalar :math:`a_t` per step equals masked attention
:math:`Y = (L \\odot C B^\\top) X` with the 1-semiseparable mask
:math:`L_{ts} = a_{s+1} \\cdots a_t`. Constant :math:`a_t = \\gamma` is RetNet's retention.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.recurrent.core.base import ScanResult
from generativeaikit.recurrent.utils.checks import (
    FloatArray,
    chunk_size,
    float_array,
    per_step,
    qkv,
)

__all__ = ["segsum_mask", "ssd_chunked", "ssd_quadratic", "ssd_recurrent"]


def _decay(a: float | FloatArray, T: int) -> FloatArray:
    arr = per_step(a, "a", T, 0.0, 1.0)
    if np.any(arr == 0.0):
        raise ValueError("a must be positive")
    return arr


def segsum_mask(a: FloatArray) -> FloatArray:
    """The semiseparable mask :math:`L_{ts} = \\exp(\\sum_{s < i \\le t} \\log a_i)`, t >= s.

    Dao and Gu (2024), eq. 4, computed from cumulative log decays.

    Parameters
    ----------
    a
        ``(T,)`` decay of each step, in ``(0, 1]``.

    Returns
    -------
    numpy.ndarray
        ``(T, T)`` lower-triangular mask with a unit diagonal, output steps in rows.

    Examples
    --------
    >>> segsum_mask(np.array([1.0, 0.5, 0.5])).tolist()
    [[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.25, 0.5, 1.0]]
    """
    arr = _decay(float_array(a, "a", 1), np.shape(a)[0])
    cum = np.cumsum(np.log(arr))
    diff = cum[:, None] - cum[None, :]
    return np.where(
        np.tril(np.ones((arr.size, arr.size), dtype=bool)), np.exp(np.minimum(diff, 0.0)), 0.0
    )


def ssd_recurrent(x: FloatArray, a: float | FloatArray, B: FloatArray, C: FloatArray) -> ScanResult:
    """The SSD layer as a linear recurrence over an ``(N, P)`` state.

    Parameters
    ----------
    x
        ``(T, P)`` inputs (one head of ``P`` channels).
    a
        Decay per step in ``(0, 1]``, a scalar or ``(T,)``; in Mamba-2,
        :math:`a_t = \\exp(\\Delta_t A)`.
    B, C
        ``(T, N)`` input and output projections, chosen by the input.

    Returns
    -------
    ScanResult
        Outputs ``(T, P)`` and the final ``(N, P)`` state.
    """
    Cm, Bm, X = qkv(C, B, x)
    av = _decay(a, X.shape[0])
    h = np.zeros((Bm.shape[1], X.shape[1]))
    out = np.empty_like(X)
    for t in range(X.shape[0]):
        h = av[t] * h + np.outer(Bm[t], X[t])
        out[t] = Cm[t] @ h
    return ScanResult(outputs=out, state=h)


def ssd_quadratic(x: FloatArray, a: float | FloatArray, B: FloatArray, C: FloatArray) -> FloatArray:
    """The SSD layer as masked attention, :math:`Y = (L \\odot C B^\\top) X`.

    Dao and Gu (2024), eq. 16. Equal to :func:`ssd_recurrent`.

    Parameters
    ----------
    x
        ``(T, P)`` inputs (one head of ``P`` channels).
    a
        Decay per step in ``(0, 1]``, a scalar or ``(T,)``.
    B, C
        ``(T, N)`` input and output projections, chosen by the input.

    Returns
    -------
    numpy.ndarray
        ``(T, P)`` outputs.
    """
    Cm, Bm, X = qkv(C, B, x)
    L = segsum_mask(_decay(a, X.shape[0]))
    return np.asarray((L * (Cm @ Bm.T)) @ X, dtype=np.float64)


def ssd_chunked(
    x: FloatArray, a: float | FloatArray, B: FloatArray, C: FloatArray, chunk: int = 4
) -> ScanResult:
    """The SSD block decomposition: quadratic inside chunks, a recurrence over chunk states.

    For a chunk with in-chunk cumulative decays :math:`g_j = a_1 \\cdots a_j`, the output is
    :math:`(L \\odot CB^\\top) X + g \\odot (C h)` and the carried state becomes
    :math:`g_B h + B^\\top ((g_B / g) \\odot X)` (Dao and Gu, 2024, sec. 6).

    Parameters
    ----------
    x
        ``(T, P)`` inputs (one head of ``P`` channels).
    a
        Decay per step in ``(0, 1]``, a scalar or ``(T,)``.
    B, C
        ``(T, N)`` input and output projections, chosen by the input.
    chunk
        Steps per chunk, at least 1; the last chunk may be shorter. It changes the cost, not
        the result.

    Returns
    -------
    ScanResult
        Outputs ``(T, P)`` and the final state.
    """
    Cm, Bm, X = qkv(C, B, x)
    chunk_size(chunk)
    av = _decay(a, X.shape[0])
    h = np.zeros((Bm.shape[1], X.shape[1]))
    parts = []
    for s in range(0, X.shape[0], chunk):
        sl = slice(s, s + chunk)
        g = np.cumprod(av[sl])
        Cc, Bc, Xc = Cm[sl], Bm[sl], X[sl]
        parts.append((segsum_mask(av[sl]) * (Cc @ Bc.T)) @ Xc + g[:, None] * (Cc @ h))
        h = g[-1] * h + Bc.T @ ((g[-1] / g)[:, None] * Xc)
    return ScanResult(outputs=np.concatenate(parts), state=h)
