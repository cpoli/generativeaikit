"""Retention (RetNet): one decayed memory with recurrent, parallel and chunkwise forms.

Sun et al. (2023) wrote :math:`S_n = \\gamma S_{n-1} + k_n^\\top v_n`,
:math:`o_n = q_n S_n`, which unrolls to :math:`O = (QK^\\top \\odot D) V` with
:math:`D_{nm} = \\gamma^{n-m}` for :math:`n \\ge m`.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.recurrent.core.base import ScanResult
from generativeaikit.recurrent.utils.checks import FloatArray, chunk_size, qkv

__all__ = [
    "decay_mask",
    "retention_chunkwise",
    "retention_parallel",
    "retention_recurrent",
    "retnet_decays",
]


def _gamma(gamma: float) -> None:
    _validation.probability(gamma, "gamma")


def decay_mask(T: int, gamma: float) -> FloatArray:
    """The causal decay matrix :math:`D_{nm} = \\gamma^{n-m}` for :math:`n \\ge m`, else 0.

    Sun et al. (2023), eq. 5.

    Parameters
    ----------
    T
        Sequence length.
    gamma
        Decay per step, in ``[0, 1]``; 1 never forgets.

    Returns
    -------
    numpy.ndarray
        ``(T, T)`` lower-triangular mask, output steps in rows.

    Examples
    --------
    >>> decay_mask(3, 0.5).tolist()
    [[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.25, 0.5, 1.0]]
    """
    _validation.integer(T, "T", 1)
    _gamma(gamma)
    n = np.arange(T)
    diff = n[:, None] - n[None, :]
    return np.where(diff >= 0, float(gamma) ** np.maximum(diff, 0), 0.0)


def retention_recurrent(q: FloatArray, k: FloatArray, v: FloatArray, gamma: float) -> ScanResult:
    """Retention as an RNN: :math:`S_n = \\gamma S_{n-1} + k_n^\\top v_n`, :math:`o_n = q_n S_n`.

    Sun et al. (2023), eq. 6.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    gamma
        Decay per step, in ``[0, 1]``; 1 never forgets.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final ``(d_k, d_v)`` state.
    """
    Q, K, V = qkv(q, k, v)
    _gamma(gamma)
    S = np.zeros((K.shape[1], V.shape[1]))
    out = np.empty((Q.shape[0], V.shape[1]))
    for n in range(K.shape[0]):
        S = gamma * S + np.outer(K[n], V[n])
        out[n] = Q[n] @ S
    return ScanResult(outputs=out, state=S)


def retention_parallel(q: FloatArray, k: FloatArray, v: FloatArray, gamma: float) -> FloatArray:
    """Retention for training: :math:`(QK^\\top \\odot D) V`, Sun et al. (2023), eq. 5.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    gamma
        Decay per step, in ``[0, 1]``; 1 never forgets.

    Returns
    -------
    numpy.ndarray
        ``(T, d_v)`` outputs, equal to :func:`retention_recurrent`.
    """
    Q, K, V = qkv(q, k, v)
    return np.asarray(((Q @ K.T) * decay_mask(Q.shape[0], gamma)) @ V, dtype=np.float64)


def retention_chunkwise(
    q: FloatArray, k: FloatArray, v: FloatArray, gamma: float, chunk: int = 4
) -> ScanResult:
    """Chunkwise retention: parallel inside each chunk, recurrent between chunks.

    For a chunk of length :math:`B` with in-chunk index :math:`j`, the output is
    :math:`(Q K^\\top \\odot D) V + (Q S)\\,\\gamma^{j+1}` and the state becomes
    :math:`\\gamma^B S + K^\\top (V \\odot \\gamma^{B-1-j})` (Sun et al., 2023, eq. 7).

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    gamma
        Decay per step, in ``[0, 1]``; 1 never forgets.
    chunk
        Steps per chunk, at least 1; the last chunk may be shorter. It changes the cost, not
        the result.

    Returns
    -------
    ScanResult
        Outputs ``(T, d_v)`` and the final state.
    """
    Q, K, V = qkv(q, k, v)
    _gamma(gamma)
    chunk_size(chunk)
    S = np.zeros((K.shape[1], V.shape[1]))
    parts = []
    for s in range(0, K.shape[0], chunk):
        Qc, Kc, Vc = Q[s : s + chunk], K[s : s + chunk], V[s : s + chunk]
        B = Qc.shape[0]
        j = np.arange(B)
        inner = ((Qc @ Kc.T) * decay_mask(B, gamma)) @ Vc
        parts.append(inner + (Qc @ S) * (gamma ** (j + 1.0))[:, None])
        S = gamma**B * S + Kc.T @ (Vc * (gamma ** (B - 1.0 - j))[:, None])
    return ScanResult(outputs=np.concatenate(parts), state=S)


def retnet_decays(n_heads: int) -> FloatArray:
    """The multi-scale head decays :math:`\\gamma_h = 1 - 2^{-5-h}`, Sun et al. (2023), sec. 2.2.

    Parameters
    ----------
    n_heads
        Number of retention heads.

    Returns
    -------
    numpy.ndarray
        ``(n_heads,)`` decays, rising towards 1, so later heads remember longer.

    Examples
    --------
    >>> retnet_decays(3).tolist()
    [0.96875, 0.984375, 0.9921875]
    """
    _validation.integer(n_heads, "n_heads", 1)
    return np.asarray(1.0 - 2.0 ** (-5.0 - np.arange(n_heads)), dtype=np.float64)
