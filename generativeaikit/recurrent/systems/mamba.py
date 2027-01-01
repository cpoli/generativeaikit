"""Mamba's selective scan, as a plain loop and as a parallel associative scan.

Gu and Dao (2023) made the SSM parameters functions of the input:
:math:`h_t = \\exp(\\Delta_t A) \\odot h_{t-1} + \\Delta_t B_t x_t`, :math:`y_t = C_t h_t`.
A large :math:`\\Delta_t` resets the state to the current token; a small one ignores it.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.recurrent.core.base import ScanResult
from generativeaikit.recurrent.utils.checks import FloatArray, float_array

__all__ = ["associative_scan", "selective_scan", "selective_scan_parallel", "softplus"]


def softplus(x: FloatArray) -> FloatArray:
    """:math:`\\log(1 + e^x)`, computed stably; Mamba's map from a projection to :math:`\\Delta`.

    Parameters
    ----------
    x
        Any real array.

    Returns
    -------
    numpy.ndarray
        Positive values, with the shape of ``x``.

    Examples
    --------
    >>> softplus(np.array([0.0])).round(4).tolist()
    [0.6931]
    """
    out: FloatArray = np.logaddexp(0.0, x)
    return out


def _check(
    x: FloatArray, delta: FloatArray, A: FloatArray, B: FloatArray, C: FloatArray
) -> tuple[FloatArray, ...]:
    X = float_array(x, "x", 2)
    Dt = float_array(delta, "delta", 2)
    Am = float_array(A, "A", 2)
    Bm = float_array(B, "B", 2)
    Cm = float_array(C, "C", 2)
    T, D = X.shape
    N = Am.shape[1]
    if Dt.shape != (T, D) or Am.shape[0] != D or Bm.shape != (T, N) or Cm.shape != (T, N):
        raise ValueError("expected x, delta (T, D); A (D, N); B, C (T, N)")
    if np.any(Dt < 0):
        raise ValueError("delta must be nonnegative")
    return X, Dt, Am, Bm, Cm


def selective_scan(
    x: FloatArray, delta: FloatArray, A: FloatArray, B: FloatArray, C: FloatArray
) -> ScanResult:
    """The selective SSM of Mamba as a plain NumPy loop over time.

    Gu and Dao (2023), Algorithm 2, with the simplified discretization
    :math:`\\bar A = \\exp(\\Delta A)`, :math:`\\bar B = \\Delta B`.

    Parameters
    ----------
    x
        ``(T, D)`` input channels.
    delta
        ``(T, D)`` nonnegative step sizes, one per channel and step.
    A
        ``(D, N)`` state matrix diagonals (negative for decay).
    B, C
        ``(T, N)`` input-dependent projections, shared by the channels.

    Returns
    -------
    ScanResult
        Outputs ``(T, D)`` and the final ``(D, N)`` state.

    Examples
    --------
    >>> x = np.array([[1.0], [0.0]]); one = np.ones((2, 1))
    >>> selective_scan(x, one, -np.ones((1, 1)), one, one).outputs.round(4).ravel().tolist()
    [1.0, 0.3679]
    """
    X, Dt, Am, Bm, Cm = _check(x, delta, A, B, C)
    T, D = X.shape
    h = np.zeros((D, Am.shape[1]))
    out = np.empty((T, D))
    for t in range(T):
        h = np.exp(Dt[t][:, None] * Am) * h + (Dt[t] * X[t])[:, None] * Bm[t][None, :]
        out[t] = h @ Cm[t]
    return ScanResult(outputs=out, state=h)


def associative_scan(a: FloatArray, b: FloatArray) -> FloatArray:
    """All prefixes of :math:`h_t = a_t h_{t-1} + b_t` in :math:`\\lceil\\log_2 T\\rceil` rounds.

    The recurrence starts from :math:`h_{-1} = 0`.

    Elements :math:`(a, b)` compose by
    :math:`(a_1, b_1) \\bullet (a_2, b_2) = (a_1 a_2, a_2 b_1 + b_2)`,
    an associative operator, so the Hillis-Steele doubling scan applies (Blelloch, 1990;
    Martin and Cundy, 2018). Scans along axis 0.

    Parameters
    ----------
    a
        ``(T, ...)`` multipliers, one entry per step along axis 0.
    b
        Increments, with the shape of ``a``.

    Returns
    -------
    numpy.ndarray
        Every state :math:`h_0, \\dots, h_{T-1}`, with the shape of ``a``.

    Examples
    --------
    >>> associative_scan(np.array([1.0, 0.5, 0.5]), np.array([1.0, 1.0, 1.0])).tolist()
    [1.0, 1.5, 1.75]
    """
    A = np.array(a, dtype=np.float64)
    Bv = np.array(b, dtype=np.float64)
    if A.shape != Bv.shape:
        raise ValueError("a and b must have the same shape")
    shift = 1
    while shift < A.shape[0]:
        A_prev, B_prev = A[:-shift], Bv[:-shift]
        Bv = np.concatenate([Bv[:shift], A[shift:] * B_prev + Bv[shift:]])
        A = np.concatenate([A[:shift], A[shift:] * A_prev])
        shift *= 2
    return Bv


def selective_scan_parallel(
    x: FloatArray, delta: FloatArray, A: FloatArray, B: FloatArray, C: FloatArray
) -> ScanResult:
    """:func:`selective_scan` computed by :func:`associative_scan` over all ``(T, D, N)`` states.

    Equal to the loop. The doubling scan used here does :math:`O(T \\log T)` work; the
    hardware kernel of Gu and Dao (2023) uses a work-efficient scan, :math:`O(T)`.

    Parameters
    ----------
    x
        ``(T, D)`` input channels.
    delta
        ``(T, D)`` nonnegative step sizes, one per channel and step.
    A
        ``(D, N)`` state matrix diagonals (negative for decay).
    B, C
        ``(T, N)`` input-dependent projections, shared by the channels.

    Returns
    -------
    ScanResult
        Outputs ``(T, D)`` and the final ``(D, N)`` state.
    """
    X, Dt, Am, Bm, Cm = _check(x, delta, A, B, C)
    a = np.exp(Dt[:, :, None] * Am[None])
    b = (Dt * X)[:, :, None] * Bm[:, None, :]
    H = associative_scan(a, b)
    return ScanResult(outputs=np.einsum("tdn,tn->td", H, Cm), state=H[-1])
