"""RWKV's WKV operator: a decaying softmax over the past, computed as an RNN.

Peng et al. (2023), eq. 14:

.. math::

    \\mathrm{wkv}_t = \\frac{\\sum_{i<t} e^{-(t-1-i)w + k_i} v_i + e^{u + k_t} v_t}
                          {\\sum_{i<t} e^{-(t-1-i)w + k_i} + e^{u + k_t}}
"""

from __future__ import annotations

import numpy as np

from generativeaikit.recurrent.core.base import ScanResult
from generativeaikit.recurrent.utils.checks import FloatArray, float_array

__all__ = ["wkv_parallel", "wkv_recurrent"]


def _check(k: FloatArray, v: FloatArray, w: FloatArray, u: FloatArray) -> tuple[FloatArray, ...]:
    K = float_array(k, "k", 2)
    V = float_array(v, "v", 2)
    W = float_array(w, "w", 1)
    U = float_array(u, "u", 1)
    if V.shape != K.shape or W.shape != (K.shape[1],) or U.shape != (K.shape[1],):
        raise ValueError("expected k, v (T, D) and w, u (D,)")
    if np.any(W < 0):
        raise ValueError("w must be nonnegative")
    return K, V, W, U


def wkv_recurrent(k: FloatArray, v: FloatArray, w: FloatArray, u: FloatArray) -> ScanResult:
    """WKV as an RNN with a numerator, a denominator and a running maximum exponent.

    The state :math:`(a, b, p)` holds :math:`a = \\sum e^{\\cdot - p} v`,
    :math:`b = \\sum e^{\\cdot - p}` so no exponential overflows (Peng et al., 2023,
    appendix D).

    Parameters
    ----------
    k, v
        ``(T, D)`` keys and values, one channel per column.
    w
        ``(D,)`` nonnegative decay per channel.
    u
        ``(D,)`` bonus for the current token.

    Returns
    -------
    ScanResult
        Outputs ``(T, D)`` and the final state stacked as ``(3, D)`` rows ``a, b, p``.
    """
    K, V, W, U = _check(k, v, w, u)
    D = K.shape[1]
    a, b, p = np.zeros(D), np.zeros(D), np.full(D, -np.inf)
    out = np.empty_like(K)
    for t in range(K.shape[0]):
        cur = U + K[t]
        m = np.maximum(p, cur)
        e1, e2 = np.exp(p - m), np.exp(cur - m)
        out[t] = (e1 * a + e2 * V[t]) / (e1 * b + e2)
        decayed = p - W
        m = np.maximum(decayed, K[t])
        e1, e2 = np.exp(decayed - m), np.exp(K[t] - m)
        a, b, p = e1 * a + e2 * V[t], e1 * b + e2, m
    return ScanResult(outputs=out, state=np.stack([a, b, p]))


def wkv_parallel(k: FloatArray, v: FloatArray, w: FloatArray, u: FloatArray) -> FloatArray:
    """WKV as attention: a softmax over positions with logits :math:`-(t-1-i)w + k_i`.

    The current position gets :math:`u + k_t` instead. Equal to :func:`wkv_recurrent`.

    Parameters
    ----------
    k, v
        ``(T, D)`` keys and values, one channel per column.
    w
        ``(D,)`` nonnegative decay per channel.
    u
        ``(D,)`` bonus for the current token.

    Returns
    -------
    numpy.ndarray
        ``(T, D)`` outputs.
    """
    K, V, W, U = _check(k, v, w, u)
    T = K.shape[0]
    t = np.arange(T)
    lag = (t[:, None] - 1 - t[None, :]).astype(np.float64)
    logits = -lag[:, :, None] * W + K[None, :, :]
    logits[t, t] = U + K
    logits = np.where((t[:, None] >= t[None, :])[:, :, None], logits, -np.inf)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return np.asarray(np.einsum("tid,id->td", e, V) / e.sum(axis=1), dtype=np.float64)
