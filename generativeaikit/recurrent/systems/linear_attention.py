"""Softmax attention, linear attention and additive fast weights as a recurrence.

Katharopoulos et al. (2020) replaced :math:`\\exp(q^\\top k)` by a feature-map product
:math:`\\phi(q)^\\top\\phi(k)`, which turns causal attention into an RNN with a matrix state.
With the identity feature map and no normalizer the same recurrence is Schmidhuber's (1992)
fast-weight memory, written by outer products.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.recurrent.core.base import ScanResult
from generativeaikit.recurrent.utils.checks import FloatArray, qkv

__all__ = [
    "fast_weights",
    "feature_map",
    "linear_attention_parallel",
    "linear_attention_recurrent",
    "softmax_attention",
]

_FEATURES = ("elu", "identity")


def feature_map(x: FloatArray, kind: str = "elu") -> FloatArray:
    """The positive feature map :math:`\\phi(x) = \\mathrm{elu}(x) + 1`, or the identity.

    Katharopoulos et al. (2020), eq. 7.

    Parameters
    ----------
    x
        Queries or keys, of any shape.
    kind
        ``"elu"`` for :math:`\\mathrm{elu}(x) + 1`, or ``"identity"``.

    Returns
    -------
    numpy.ndarray
        The features, with the shape of ``x``.

    Raises
    ------
    ValueError
        Unknown ``kind``.

    Examples
    --------
    >>> feature_map(np.array([-1.0, 0.0, 2.0])).round(3).tolist()
    [0.368, 1.0, 3.0]
    """
    if kind not in _FEATURES:
        raise ValueError(f"kind must be one of {_FEATURES}, not {kind!r}")
    if kind == "identity":
        return np.array(x, dtype=np.float64)
    return np.where(x > 0, x + 1.0, np.exp(np.minimum(x, 0.0)))


def softmax_attention(
    q: FloatArray, k: FloatArray, v: FloatArray, scale: float | None = None
) -> FloatArray:
    """Causal softmax attention, the reference every linear memory is compared with.

    Vaswani et al. (2017). Each output mixes the values up to and
    including its own step.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    scale
        Factor on the scores :math:`q^\\top k`; :math:`1/\\sqrt{d_k}` when omitted.

    Returns
    -------
    numpy.ndarray
        ``(T, d_v)`` outputs.
    """
    Q, K, V = qkv(q, k, v)
    s = 1.0 / np.sqrt(Q.shape[1]) if scale is None else scale
    logits = s * (Q @ K.T)
    T = Q.shape[0]
    logits = np.where(np.tril(np.ones((T, T), dtype=bool)), logits, -np.inf)
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    out: FloatArray = w @ V
    return out


def linear_attention_recurrent(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    feature: str = "elu",
    normalize: bool = True,
    eps: float = 1e-9,
) -> ScanResult:
    """Causal linear attention run as an RNN with state :math:`S = \\sum_i \\phi(k_i)^\\top v_i`.

    Katharopoulos et al. (2020), eqs. 18-20:
    :math:`S_t = S_{t-1} + \\phi(k_t)^\\top v_t`, :math:`z_t = z_{t-1} + \\phi(k_t)` and
    :math:`o_t = \\phi(q_t) S_t / (\\phi(q_t) \\cdot z_t)`.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    feature
        ``"elu"`` (``elu + 1``) or ``"identity"``.
    normalize
        Divide by :math:`\\phi(q_t) \\cdot z_t`; without it the output is the raw memory read.
    eps
        Added to the normalizer.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final ``(d_k, d_v)`` state.
    """
    Q, K, V = qkv(q, k, v)
    fq, fk = feature_map(Q, feature), feature_map(K, feature)
    S = np.zeros((K.shape[1], V.shape[1]))
    z = np.zeros(K.shape[1])
    out = np.empty((Q.shape[0], V.shape[1]))
    for t in range(Q.shape[0]):
        S = S + np.outer(fk[t], V[t])
        z = z + fk[t]
        out[t] = fq[t] @ S
        if normalize:
            out[t] /= fq[t] @ z + eps
    return ScanResult(outputs=out, state=S)


def linear_attention_parallel(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    feature: str = "elu",
    normalize: bool = True,
    eps: float = 1e-9,
) -> FloatArray:
    """The same layer as a masked product, :math:`\\mathrm{tril}(\\phi(Q)\\phi(K)^\\top) V`.

    Katharopoulos et al. (2020), eq. 9 with a causal mask. Equal to
    :func:`linear_attention_recurrent` up to rounding.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    feature
        ``"elu"`` (``elu + 1``) or ``"identity"``.
    normalize
        Divide each output by the sum of its weights.
    eps
        Added to the normalizer.

    Returns
    -------
    numpy.ndarray
        ``(T, d_v)`` outputs.
    """
    Q, K, V = qkv(q, k, v)
    A = np.tril(feature_map(Q, feature) @ feature_map(K, feature).T)
    out: FloatArray = A @ V
    if normalize:
        out /= A.sum(axis=1, keepdims=True) + eps
    return out


def fast_weights(q: FloatArray, k: FloatArray, v: FloatArray) -> ScanResult:
    """Schmidhuber's (1992) additive fast-weight memory.

    A slow net emits a key, a value and a query each step; the fast weight matrix is
    programmed by outer products, :math:`W_t = W_{t-1} + k_t^\\top v_t`, and read by
    :math:`o_t = q_t W_t`. This is unnormalized linear attention with the identity map
    (Schlag, Irie and Schmidhuber, 2021).

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final fast weights ``(d_k, d_v)``.

    Examples
    --------
    >>> k = np.eye(2)
    >>> v = np.array([[1.0, 2.0], [3.0, 4.0]])
    >>> fast_weights(k, k, v).outputs.tolist()
    [[1.0, 2.0], [3.0, 4.0]]
    """
    return linear_attention_recurrent(q, k, v, feature="identity", normalize=False)
