"""The delta rule as a sequence layer: DeltaNet, Gated DeltaNet and exact-flow linear attention.

The state :math:`S \\in \\mathbb{R}^{d_k \\times d_v}` maps a key row to a value row. Each
write is one step of online least squares,
:math:`S_t = (I - \\beta_t k_t^\\top k_t) S_{t-1} + \\beta_t k_t^\\top v_t`, so a repeated key
overwrites its old value instead of piling on top of it (Widrow and Hoff, 1960;
Schlag, Irie and Schmidhuber, 2021).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit.recurrent.core.base import ScanResult
from generativeaikit.recurrent.utils.checks import (
    FloatArray,
    chunk_size,
    float_array,
    per_step,
    qkv,
)

__all__ = [
    "delta_rule_chunked",
    "delta_rule_recurrent",
    "efla_rate",
    "efla_chunked",
    "efla_recurrent",
    "gated_delta_chunked",
    "gated_delta_recurrent",
]


def _initial(S0: npt.ArrayLike | None, dk: int, dv: int) -> FloatArray:
    if S0 is None:
        return np.zeros((dk, dv))
    S = float_array(S0, "S0", 2)
    if S.shape != (dk, dv):
        raise ValueError(f"S0 must have shape ({dk}, {dv}), not {S.shape}")
    return np.asarray(S.copy(), dtype=np.float64)


def delta_rule_recurrent(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    beta: float | FloatArray = 1.0,
    S0: FloatArray | None = None,
) -> ScanResult:
    """DeltaNet, one step at a time.

    :math:`S_t = S_{t-1} + \\beta_t k_t^\\top (v_t - k_t S_{t-1})` and :math:`o_t = q_t S_t`
    (Schlag, Irie and Schmidhuber, 2021, eq. 26).

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys; unit-norm keys keep the update a contraction.
    v
        ``(T, d_v)`` values.
    beta
        Writing strength, a scalar or ``(T,)``, each in ``[0, 2]``.
    S0
        Optional ``(d_k, d_v)`` initial state.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final state.

    Examples
    --------
    >>> k = np.array([[1.0, 0.0], [1.0, 0.0]])
    >>> v = np.array([[5.0], [7.0]])
    >>> # the second write replaces the first
    >>> delta_rule_recurrent(k, k, v).outputs.ravel().tolist()
    [5.0, 7.0]
    """
    Q, K, V = qkv(q, k, v)
    b = per_step(beta, "beta", K.shape[0], 0.0, 2.0)
    S = _initial(S0, K.shape[1], V.shape[1])
    out = np.empty((Q.shape[0], V.shape[1]))
    for t in range(K.shape[0]):
        S = S + b[t] * np.outer(K[t], V[t] - K[t] @ S)
        out[t] = Q[t] @ S
    return ScanResult(outputs=out, state=S)


def _delta_chunk(
    Q: FloatArray, K: FloatArray, V: FloatArray, b: FloatArray, S: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """One chunk of the delta rule by the UT transform (Yang et al., 2024, sec. 3)."""
    C = K.shape[0]
    T_inv = np.eye(C) + b[:, None] * np.tril(K @ K.T, -1)
    U = np.linalg.solve(T_inv, b[:, None] * (V - K @ S))
    out = Q @ S + np.tril(Q @ K.T) @ U
    return out, S + K.T @ U


def delta_rule_chunked(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    beta: float | FloatArray = 1.0,
    chunk: int = 4,
    S0: FloatArray | None = None,
) -> ScanResult:
    """DeltaNet in chunks, with the state passed only between chunks.

    Within a chunk the pseudo-values :math:`U` solve the triangular system
    :math:`(I + \\mathrm{diag}(\\beta)\\,\\mathrm{tril}(KK^\\top, -1))\\,U
    = \\mathrm{diag}(\\beta)(V - K S_0)`;
    then :math:`O = Q S_0 + \\mathrm{tril}(QK^\\top) U` and :math:`S = S_0 + K^\\top U`
    (Yang, Wang, Zhang, Shen and Kim, 2024). Equal to :func:`delta_rule_recurrent`.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    beta
        Writing strength, a scalar or ``(T,)``, each in ``[0, 2]``.
    chunk
        Steps per chunk, at least 1; the last chunk may be shorter. It changes the cost, not
        the result.
    S0
        ``(d_k, d_v)`` initial state; zeros when omitted.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final state.
    """
    Q, K, V = qkv(q, k, v)
    chunk_size(chunk)
    b = per_step(beta, "beta", K.shape[0], 0.0, 2.0)
    S = _initial(S0, K.shape[1], V.shape[1])
    parts = []
    for s in range(0, K.shape[0], chunk):
        sl = slice(s, s + chunk)
        o, S = _delta_chunk(Q[sl], K[sl], V[sl], b[sl], S)
        parts.append(o)
    return ScanResult(outputs=np.concatenate(parts), state=S)


def gated_delta_recurrent(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    alpha: float | FloatArray,
    beta: float | FloatArray = 1.0,
) -> ScanResult:
    """Gated DeltaNet: decay the whole memory, then make a delta-rule write.

    :math:`S_t = \\alpha_t (I - \\beta_t k_t^\\top k_t) S_{t-1} + \\beta_t k_t^\\top v_t`
    (Yang, Kautz and Hatamizadeh, 2025, eq. 10). ``alpha`` in ``(0, 1]`` erases everything
    a little; ``beta`` erases one key exactly.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    alpha
        Fraction of the memory kept at each step, a scalar or ``(T,)``, each in ``(0, 1]``.
    beta
        Writing strength, a scalar or ``(T,)``, each in ``[0, 2]``.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final state.
    """
    Q, K, V = qkv(q, k, v)
    a = per_step(alpha, "alpha", K.shape[0], 0.0, 1.0)
    if np.any(a == 0.0):
        raise ValueError("alpha must be positive")
    b = per_step(beta, "beta", K.shape[0], 0.0, 2.0)
    S = np.zeros((K.shape[1], V.shape[1]))
    out = np.empty((Q.shape[0], V.shape[1]))
    for t in range(K.shape[0]):
        S = a[t] * (S - b[t] * np.outer(K[t], K[t] @ S)) + b[t] * np.outer(K[t], V[t])
        out[t] = Q[t] @ S
    return ScanResult(outputs=out, state=S)


def gated_delta_chunked(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    alpha: float | FloatArray,
    beta: float | FloatArray = 1.0,
    chunk: int = 4,
) -> ScanResult:
    """Gated DeltaNet in chunks.

    With :math:`\\gamma_t = \\prod_{i \\le t} \\alpha_i` inside a chunk, the rescaled state
    :math:`\\tilde S_t = S_t / \\gamma_t` follows the ungated delta rule with values
    :math:`v_t / \\gamma_t`, so each chunk is one :func:`delta_rule_chunked` step and
    :math:`o_t = \\gamma_t\\, q_t \\tilde S_t`. Equal to :func:`gated_delta_recurrent`.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    alpha
        Fraction of the memory kept at each step, a scalar or ``(T,)``, each in ``(0, 1]``.
    beta
        Writing strength, a scalar or ``(T,)``, each in ``[0, 2]``.
    chunk
        Steps per chunk, at least 1; the last chunk may be shorter. It changes the cost, not
        the result.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final state.
    """
    Q, K, V = qkv(q, k, v)
    chunk_size(chunk)
    a = per_step(alpha, "alpha", K.shape[0], 0.0, 1.0)
    if np.any(a == 0.0):
        raise ValueError("alpha must be positive")
    b = per_step(beta, "beta", K.shape[0], 0.0, 2.0)
    S = np.zeros((K.shape[1], V.shape[1]))
    parts = []
    for s in range(0, K.shape[0], chunk):
        sl = slice(s, s + chunk)
        g = np.cumprod(a[sl])
        o, S_tilde = _delta_chunk(Q[sl], K[sl], V[sl] / g[:, None], b[sl], S)
        parts.append(g[:, None] * o)
        S = g[-1] * S_tilde
    return ScanResult(outputs=np.concatenate(parts), state=S)


def efla_rate(k: FloatArray, beta: float | FloatArray = 1.0) -> FloatArray:
    """The exact-flow writing rate :math:`\\alpha_t = (1 - e^{-\\beta_t \\lambda_t}) / \\lambda_t`.

    :math:`\\lambda_t = \\lVert k_t \\rVert^2`; :math:`\\alpha_t = \\beta_t` when
    :math:`\\lambda_t = 0`. Lei, Zhang and Poria (2025), eq. 15. Since
    :math:`\\alpha = \\beta - \\tfrac12\\beta^2\\lambda + O(\\beta^3\\lambda^2)`, the delta
    rule is the explicit Euler step of the same flow (eq. 28).

    Parameters
    ----------
    k
        ``(T, d_k)`` keys, not necessarily normalized.
    beta
        Integration time, a scalar or ``(T,)``, nonnegative.

    Returns
    -------
    numpy.ndarray
        ``(T,)`` rates, each in ``[0, 1/\\lambda_t]``.

    Examples
    --------
    >>> efla_rate(np.array([[0.0, 0.0], [1.0, 0.0]]), 1.0).round(4).tolist()
    [1.0, 0.6321]
    """
    K = float_array(k, "k", 2)
    b = per_step(beta, "beta", K.shape[0], 0.0, np.inf)
    lam = np.einsum("td,td->t", K, K)
    safe = np.where(lam > 0, lam, 1.0)
    return np.where(lam > 0, -np.expm1(-b * lam) / safe, b)


def efla_recurrent(
    q: FloatArray, k: FloatArray, v: FloatArray, beta: float | FloatArray = 1.0
) -> ScanResult:
    """Exact flow linear attention: the delta rule with its step solved in closed form.

    Each step integrates :math:`dS/d\\tau = -k_t^\\top k_t S + k_t^\\top v_t` exactly for time
    :math:`\\beta_t`, giving
    :math:`S_t = (I - \\alpha_t k_t^\\top k_t) S_{t-1} + \\alpha_t k_t^\\top v_t`
    with :math:`\\alpha_t` from :func:`efla_rate`. Stable for any :math:`\\beta \\ge 0` and
    any key norm, where the delta rule diverges once :math:`\\beta\\lVert k\\rVert^2 > 2`.
    Lei, Zhang and Poria (2025).

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys; the keys need not be normalized.
    v
        ``(T, d_v)`` values.
    beta
        Integration time, a scalar or ``(T,)``, nonnegative.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final state.
    """
    Q, K, V = qkv(q, k, v)
    a = efla_rate(K, beta)
    S = np.zeros((K.shape[1], V.shape[1]))
    out = np.empty((Q.shape[0], V.shape[1]))
    for t in range(K.shape[0]):
        S = S + a[t] * np.outer(K[t], V[t] - K[t] @ S)
        out[t] = Q[t] @ S
    return ScanResult(outputs=out, state=S)


def efla_chunked(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    beta: float | FloatArray = 1.0,
    chunk: int = 4,
) -> ScanResult:
    """Exact flow linear attention in chunks, by the DeltaNet UT transform with rates.

    Equal to :func:`efla_recurrent`; Lei, Zhang and Poria (2025), sec. 4.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys; the keys need not be normalized.
    v
        ``(T, d_v)`` values.
    beta
        Integration time, a scalar or ``(T,)``, nonnegative.
    chunk
        Steps per chunk, at least 1; the last chunk may be shorter. It changes the cost, not
        the result.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final state.
    """
    Q, K, V = qkv(q, k, v)
    chunk_size(chunk)
    a = efla_rate(K, beta)
    S = np.zeros((K.shape[1], V.shape[1]))
    parts = []
    for s in range(0, K.shape[0], chunk):
        sl = slice(s, s + chunk)
        o, S = _delta_chunk(Q[sl], K[sl], V[sl], a[sl], S)
        parts.append(o)
    return ScanResult(outputs=np.concatenate(parts), state=S)
