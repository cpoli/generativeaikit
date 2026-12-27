"""Online softmax and FlashAttention, with slow-memory traffic counted in elements.

NumPy has no on-chip SRAM to tile into, so the tiled loops here are slower than one
big matrix product: what they reproduce is the *arithmetic* (exactly the same output,
to rounding) and the *memory traffic* (how many elements cross between slow memory
and fast memory), which is what makes FlashAttention fast on a GPU.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.efficiency.core.base import AttentionResult, OnlineSoftmax

__all__ = [
    "block_sizes",
    "flash_attention",
    "merge_softmax_stats",
    "naive_attention",
    "online_softmax",
]

Array = npt.NDArray[Any]


def online_softmax(x: Array) -> OnlineSoftmax:
    """Softmax along the last axis with a single pass for the max and the normalizer.

    For each new element ``x_j`` the running max ``m`` and the running sum ``d`` of
    ``exp(x - m)`` are updated together:

    ``m_j = max(m_(j-1), x_j)``,  ``d_j = d_(j-1) exp(m_(j-1) - m_j) + exp(x_j - m_j)``.

    That fuses the first two passes of the safe softmax (max, then sum), so each input
    is read twice instead of three times.

    Parameters
    ----------
    x : numpy.ndarray
        Logits; the softmax runs along the last axis, which must be nonempty.

    Returns
    -------
    OnlineSoftmax

    References
    ----------
    Milakov and Gimelshein, *Online normalizer calculation for softmax*, arXiv 2018,
    Algorithm 3.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> s = ef.online_softmax(np.array([1.0, 3.0, 2.0]))
    >>> s.probs.round(4).tolist(), float(s.max), s.accesses
    ([0.09, 0.6652, 0.2447], 3.0, 3)
    """
    x = _validation.array(x, "x")
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("x needs a nonempty last axis")
    m = np.full(x.shape[:-1], -np.inf)
    d = np.zeros(x.shape[:-1])
    for j in range(x.shape[-1]):
        new = np.maximum(m, x[..., j])
        d = d * np.exp(m - new) + np.exp(x[..., j] - new)
        m = new
    probs = np.exp(x - m[..., None]) / d[..., None]
    return OnlineSoftmax(probs=probs, max=m, normalizer=d, accesses=3)


def merge_softmax_stats(m1: Array, d1: Array, m2: Array, d2: Array) -> tuple[Array, Array]:
    """Combine the ``(max, normalizer)`` of two chunks into those of their union.

    ``m = max(m1, m2)``, ``d = d1 exp(m1 - m) + d2 exp(m2 - m)``. The operation is
    associative and commutative, so chunks can be reduced in any order or in parallel.
    An empty chunk is ``(-inf, 0)``.

    Parameters
    ----------
    m1, d1, m2, d2 : numpy.ndarray
        Running maxima and normalizers.

    Returns
    -------
    tuple of numpy.ndarray
        ``(m, d)``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> m, d = ef.merge_softmax_stats(np.array(1.0), np.array(1.0), np.array(1.0), np.array(1.0))
    >>> float(m), float(d)
    (1.0, 2.0)
    """
    m = np.maximum(m1, m2)
    safe = np.where(np.isneginf(m), 0.0, m)
    with np.errstate(invalid="ignore"):
        d = d1 * np.exp(m1 - safe) + d2 * np.exp(m2 - safe)
    return m, d


def _check(q: Array, k: Array, v: Array) -> tuple[Array, Array, Array, int]:
    q = _validation.array(q, "q")
    k = _validation.array(k, "k")
    v = _validation.array(v, "v")
    if q.ndim < 2 or q.shape != k.shape or k.shape != v.shape:
        raise ValueError(f"q, k, v must share a shape (..., N, d), not {q.shape}, {k.shape}")
    return q, k, v, math.prod(q.shape[:-2])


def _scores(q: Array, k: Array, rows: Array, cols: Array, causal: bool) -> Array:
    s: Array = q @ np.swapaxes(k, -1, -2) / math.sqrt(q.shape[-1])
    if not causal:
        return s
    masked: Array = np.where(cols[None, :] > rows[:, None], -np.inf, s)
    return masked


def naive_attention(q: Array, k: Array, v: Array, causal: bool = False) -> AttentionResult:
    """Standard attention, materializing the ``N x N`` scores and probabilities.

    Traffic follows Algorithm 0 of the FlashAttention paper: read ``Q, K`` and write
    ``S``; read ``S`` and write ``P``; read ``P, V`` and write ``O``, in all
    ``4Nd + 4N^2`` elements (plus ``N`` for the log-sum-exp) per head.

    Parameters
    ----------
    q, k, v : numpy.ndarray
        ``(..., N, d)`` queries, keys and values.
    causal : bool
        Mask key ``j > i`` for query ``i``.

    Returns
    -------
    AttentionResult

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> x = np.eye(2)
    >>> r = ef.naive_attention(x, x, x, causal=True)
    >>> r.out[0].tolist(), r.traffic
    ([1.0, 0.0], 34)
    """
    q, k, v, heads = _check(q, k, v)
    N, d = q.shape[-2:]
    idx = np.arange(N)
    s = _scores(q, k, idx, idx, causal)
    m = np.max(s, axis=-1, keepdims=True)
    p = np.exp(s - m)
    total = np.sum(p, axis=-1, keepdims=True)
    out = (p / total) @ v
    lse = (m + np.log(total))[..., 0]
    reads = heads * (2 * N * d + N * N + N * N + N * d)
    writes = heads * (N * N + N * N + N * d + N)
    return AttentionResult(out=out, lse=lse, reads=reads, writes=writes)


def block_sizes(sram: int, d: int) -> tuple[int, int]:
    """FlashAttention's block sizes for an SRAM of ``sram`` elements and head size ``d``.

    ``B_c = ceil(M / 4d)`` key rows and ``B_r = min(B_c, d)`` query rows, so that the
    tiles of ``Q, K, V, O`` fit in on-chip memory together.

    Parameters
    ----------
    sram : int
        On-chip memory ``M``, in elements.
    d : int
        Head dimension.

    Returns
    -------
    tuple of int
        ``(B_r, B_c)``.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> ef.block_sizes(1024, 16)
    (16, 16)
    """
    _validation.integer(sram, "sram", minimum=1)
    _validation.integer(d, "d", minimum=1)
    bc = math.ceil(sram / (4 * d))
    return min(bc, d), bc


def flash_attention(
    q: Array, k: Array, v: Array, block_q: int = 16, block_k: int = 16, causal: bool = False
) -> AttentionResult:
    """Tiled exact attention that never stores the ``N x N`` matrix (Algorithm 1).

    The outer loop loads one block of keys and values; the inner loop visits every block
    of queries, reading its partial output ``O_i`` and statistics ``(m_i, l_i)`` and
    folding the new keys in with the online-softmax rescaling:

    ``m_new = max(m_i, rowmax(S_ij))``,
    ``l_new = e^(m_i - m_new) l_i + rowsum(e^(S_ij - m_new))``,
    ``O_i <- (l_i e^(m_i - m_new) O_i + e^(S_ij - m_new) V_j) / l_new``.

    Slow-memory traffic per head is ``2Nd`` reads for ``K, V`` plus, for each of the
    ``T_c = N / B_c`` key blocks, reading and writing all of ``Q``-side state:
    ``Theta(N^2 d^2 / M)`` in total, against ``Theta(Nd + N^2)`` for
    :func:`naive_attention`.

    Parameters
    ----------
    q, k, v : numpy.ndarray
        ``(..., N, d)`` queries, keys and values.
    block_q, block_k : int
        Query rows ``B_r`` and key rows ``B_c`` per tile (see :func:`block_sizes`).
    causal : bool
        Mask key ``j > i`` for query ``i``.

    Returns
    -------
    AttentionResult

    References
    ----------
    Dao, Fu, Ermon, Rudra and Ré, *FlashAttention: Fast and Memory-Efficient Exact
    Attention with IO-Awareness*, NeurIPS 2022, Algorithm 1 and Theorem 2.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> rng = np.random.default_rng(0)
    >>> q, k, v = rng.normal(size=(3, 2, 40, 8))
    >>> a = ef.flash_attention(q, k, v, 16, 8, causal=True)
    >>> b = ef.naive_attention(q, k, v, causal=True)
    >>> bool(np.max(np.abs(a.out - b.out)) < 1e-12)
    True
    """
    q, k, v, heads = _check(q, k, v)
    _validation.integer(block_q, "block_q", minimum=1)
    _validation.integer(block_k, "block_k", minimum=1)
    N, d = q.shape[-2:]
    lead = q.shape[:-2]
    out = np.zeros(q.shape)
    m = np.full((*lead, N), -np.inf)
    ell = np.zeros((*lead, N))
    reads = writes = 0
    for j0 in range(0, N, block_k):
        cols = np.arange(j0, min(j0 + block_k, N))
        kj, vj = k[..., cols, :], v[..., cols, :]
        reads += 2 * cols.size * d
        for i0 in range(0, N, block_q):
            rows = np.arange(i0, min(i0 + block_q, N))
            reads += rows.size * (2 * d + 2)  # Q_i, O_i, l_i, m_i
            s = _scores(q[..., rows, :], kj, rows, cols, causal)
            m_old, l_old = m[..., rows], ell[..., rows]
            m_new = np.maximum(m_old, np.max(s, axis=-1))
            safe = np.where(np.isneginf(m_new), 0.0, m_new)
            p = np.exp(s - safe[..., None])
            alpha = np.exp(m_old - safe)
            l_new = alpha * l_old + np.sum(p, axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                o = (alpha * l_old)[..., None] * out[..., rows, :] + p @ vj
                out[..., rows, :] = np.where(l_new[..., None] > 0, o / l_new[..., None], 0.0)
            m[..., rows], ell[..., rows] = m_new, l_new
            writes += rows.size * (d + 2)
    lse = m + np.log(ell)
    return AttentionResult(out=out, lse=lse, reads=heads * reads, writes=heads * writes)
