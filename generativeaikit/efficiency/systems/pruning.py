"""Pruning one layer: magnitude, Optimal Brain Damage, Optimal Brain Surgeon and SparseGPT.

Like :mod:`~generativeaikit.efficiency.systems.gptq`, a weight ``W`` of shape ``(in, out)`` is
judged by ``E = ||X W - X W_hat||_F^2`` on calibration inputs ``X``. The Hessian of
``E`` with respect to one output column is ``H = 2 X^T X``, the same for every column,
so ``E`` changes by ``1/2 dw^T H dw`` for a weight change ``dw`` in that column.

Deep compression's weight sharing and Huffman coding live here too.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.efficiency.core.base import CompressedLayer, SharedWeights
from generativeaikit.efficiency.systems.gptq import _layer, inverse_hessian, layer_error

__all__ = [
    "huffman_lengths",
    "kmeans_share",
    "magnitude_mask",
    "magnitude_prune",
    "obd_prune",
    "obs_prune",
    "sparsegpt_prune",
]

Array = npt.NDArray[Any]


def _count(size: int, sparsity: float) -> int:
    _validation.probability(sparsity, "sparsity")
    return int(round(sparsity * size))


def _lowest(score: Array, k: int) -> Array:
    """A keep-mask with the ``k`` lowest scores (ties broken by position) set to False."""
    keep = np.ones(score.size, dtype=bool)
    keep[np.argsort(score.reshape(-1), kind="stable")[:k]] = False
    return keep.reshape(score.shape)


def magnitude_mask(W: Array, sparsity: float) -> Array:
    """Keep the largest-magnitude weights of a layer.

    Parameters
    ----------
    W : numpy.ndarray
        Weights of any shape.
    sparsity : float
        Fraction of weights to remove, in [0, 1].

    Returns
    -------
    numpy.ndarray
        Boolean keep-mask, the shape of ``W``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.magnitude_mask(np.array([0.1, -3.0, 0.5, 2.0]), 0.5).tolist()
    [False, True, False, True]
    """
    W = _validation.array(W, "W")
    return _lowest(np.abs(W), _count(W.size, sparsity))


def magnitude_prune(W: Array, X: Array, sparsity: float) -> CompressedLayer:
    """Zero the smallest weights of a layer (Han, Pool, Tran and Dally 2015).

    Parameters
    ----------
    W : numpy.ndarray
        ``(in, out)`` weights.
    X : numpy.ndarray
        ``(N, in)`` calibration inputs, used only to report the error.
    sparsity : float
        Fraction of weights to remove.

    Returns
    -------
    CompressedLayer

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.magnitude_prune(np.diag([1.0, 2.0]), np.eye(2), 0.75).error
    1.0
    """
    W, X = _layer(W, X)
    W_hat = W * magnitude_mask(W, sparsity)
    return CompressedLayer(weight=W_hat, error=layer_error(W, W_hat, X))


def obd_prune(W: Array, X: Array, sparsity: float) -> CompressedLayer:
    """Optimal Brain Damage: remove the weights of lowest saliency ``1/2 H_ii w^2``.

    The diagonal approximation of the Hessian ignores interactions between weights, and
    the surviving weights are left alone.

    Parameters
    ----------
    W : numpy.ndarray
        ``(in, out)`` weights.
    X : numpy.ndarray
        ``(N, in)`` calibration inputs.
    sparsity : float
        Fraction of weights to remove.

    Returns
    -------
    CompressedLayer

    References
    ----------
    LeCun, Denker and Solla, *Optimal Brain Damage*, NIPS 1989, Equation 6.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> X = np.array([[10.0, 0.0], [0.0, 1.0]])
    >>> ef.obd_prune(np.array([[1.0], [2.0]]), X, 0.5).weight.ravel().tolist()
    [1.0, 0.0]
    """
    W, X = _layer(W, X)
    h = 2.0 * np.sum(X**2, axis=0)
    saliency = 0.5 * h[:, None] * W**2
    W_hat = W * _lowest(saliency, _count(W.size, sparsity))
    return CompressedLayer(weight=W_hat, error=layer_error(W, W_hat, X))


def obs_prune(W: Array, X: Array, sparsity: float, damp: float = 0.01) -> CompressedLayer:
    """Optimal Brain Surgeon: remove one weight at a time and correct all the others.

    In every output column, the weight ``q`` of least saliency ``w_q^2 / (2 [H^-1]_qq)``
    is removed and the rest move by ``dw = -w_q / [H^-1]_qq  H^-1 e_q``, which is the
    optimal correction to second order; then ``H^-1`` is downdated to the remaining
    weights. Every column loses the same number of weights.

    Parameters
    ----------
    W : numpy.ndarray
        ``(in, out)`` weights.
    X : numpy.ndarray
        ``(N, in)`` calibration inputs.
    sparsity : float
        Fraction of weights to remove from every column.
    damp : float
        Relative Hessian dampening.

    Returns
    -------
    CompressedLayer

    References
    ----------
    Hassibi and Stork, *Second Order Derivatives for Network Pruning: Optimal Brain
    Surgeon*, NIPS 1993, Equations 5 and 6.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(64, 6)) @ rng.normal(size=(6, 6))
    >>> W = rng.normal(size=(6, 3))
    >>> bool(ef.obs_prune(W, X, 0.5).error < ef.obd_prune(W, X, 0.5).error)
    True
    """
    W, X = _layer(W, X)
    k = _count(W.shape[0], sparsity)
    U, dead = inverse_hessian(X, damp)
    Hinv0 = U.T @ U
    out = W.copy()
    out[dead] = 0.0
    for j in range(W.shape[1]):
        w = out[:, j]
        Hinv = Hinv0.copy()
        alive = np.ones(W.shape[0], dtype=bool)
        for _ in range(k):
            diag = np.where(alive, np.diag(Hinv), 1.0)
            saliency = np.where(alive, w**2 / diag, np.inf)
            q = int(np.argmin(saliency))
            w -= w[q] / Hinv[q, q] * Hinv[:, q]
            w[q] = 0.0
            Hinv -= np.outer(Hinv[:, q], Hinv[q]) / Hinv[q, q]
            alive[q] = False
        w[~alive] = 0.0
    return CompressedLayer(weight=out, error=layer_error(W, out, X))


def _nm_mask(score: Array, n: int, m: int) -> Array:
    """Keep the ``m - n`` highest of every ``m`` consecutive rows, per column."""
    rows, cols = score.shape
    groups = score.reshape(rows // m, m, cols)
    order = np.argsort(groups, axis=1, kind="stable")
    keep = np.ones_like(groups, dtype=bool)
    np.put_along_axis(keep, order[:, :n], False, axis=1)
    return keep.reshape(rows, cols)


def sparsegpt_prune(
    W: Array,
    X: Array,
    sparsity: float = 0.5,
    block: int = 16,
    damp: float = 0.01,
    nm: tuple[int, int] | None = None,
) -> CompressedLayer:
    """SparseGPT: GPTQ's row-by-row error propagation, with zero as the rounding target.

    Rows are visited in blocks of ``block``. At the start of a block the mask is chosen
    on the OBS saliency ``w^2 / U_ii^2`` of the current (already corrected) weights, over
    the whole block; then each row is pruned and its error pushed onto the later rows
    exactly as in :func:`~generativeaikit.efficiency.gptq_quantize`.

    Parameters
    ----------
    W : numpy.ndarray
        ``(in, out)`` weights.
    X : numpy.ndarray
        ``(N, in)`` calibration inputs.
    sparsity : float
        Fraction of weights to remove; ignored when ``nm`` is given.
    block : int
        Rows per mask-selection block, 128 in the paper.
    damp : float
        Relative Hessian dampening.
    nm : tuple of int, optional
        ``(n, m)`` semi-structured sparsity: ``n`` zeros in every ``m`` consecutive
        inputs, for example ``(2, 4)``. ``m`` must divide ``block`` and ``in``.

    Returns
    -------
    CompressedLayer

    References
    ----------
    Frantar and Alistarh, *SparseGPT: Massive Language Models Can Be Accurately Pruned
    in One-Shot*, ICML 2023, Algorithm 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(256, 16)) @ rng.normal(size=(16, 16))
    >>> W = rng.normal(size=(16, 8))
    >>> s = ef.sparsegpt_prune(W, X, 0.5)
    >>> float(np.mean(s.weight == 0)), bool(s.error < ef.magnitude_prune(W, X, 0.5).error)
    (0.5, True)
    """
    W, X = _layer(W, X)
    _validation.integer(block, "block", minimum=1)
    rows = W.shape[0]
    if nm is not None:
        n, m = nm
        if not 0 <= n <= m or m < 1 or block % m or rows % m:
            raise ValueError(f"nm={nm} needs 0 <= n <= m with m dividing block and {rows}")
    U, dead = inverse_hessian(X, damp)
    work = W.copy()
    work[dead] = 0.0
    out = np.empty_like(work)
    for start in range(0, rows, block):
        stop = min(start + block, rows)
        score = work[start:stop] ** 2 / np.diag(U)[start:stop, None] ** 2
        if nm is None:
            keep = _lowest(score, _count(score.size, sparsity))
        else:
            keep = _nm_mask(score, n, m)
        for i in range(start, stop):
            w = work[i]
            q = w * keep[i - start]
            out[i] = q
            err = (w - q) / U[i, i]
            work[i + 1 :] -= np.outer(U[i, i + 1 :], err)
    return CompressedLayer(weight=out, error=layer_error(W, out, X))


def kmeans_share(
    W: Array, bits: int = 4, mask: Array | None = None, iters: int = 30
) -> SharedWeights:
    """Share weights through ``2^bits`` k-means centroids, initialized linearly.

    Han et al. found linear initialization (centroids evenly spaced between the smallest
    and largest weight) best, because it keeps the rare large weights represented.

    Parameters
    ----------
    W : numpy.ndarray
        Weights of any shape.
    bits : int
        Bits per code, 1 to 16.
    mask : numpy.ndarray, optional
        Boolean keep-mask from pruning; pruned weights get code ``-1``.
    iters : int
        Lloyd iterations.

    Returns
    -------
    SharedWeights

    References
    ----------
    Han, Mao and Dally, *Deep Compression*, ICLR 2016, Section 3.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> s = ef.kmeans_share(np.array([0.0, 0.1, 1.0, 1.1]), bits=1)
    >>> s.codebook.round(2).tolist(), s.codes.tolist()
    ([0.05, 1.05], [0, 0, 1, 1])
    """
    W = _validation.array(W, "W")
    _validation.integer(bits, "bits", minimum=1)
    _validation.integer(iters, "iters", minimum=0)
    if bits > 16:
        raise ValueError(f"bits must be at most 16, not {bits}")
    keep = np.ones(W.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if keep.shape != W.shape:
        raise ValueError(f"mask shape {keep.shape} does not match W {W.shape}")
    values = W[keep]
    codes = np.full(W.shape, -1, dtype=np.int64)
    if values.size == 0:
        return SharedWeights(codebook=np.zeros(2**bits), codes=codes)
    centroids = np.linspace(values.min(), values.max(), 2**bits)
    for _ in range(iters):
        assign = np.argmin(np.abs(values[:, None] - centroids[None]), axis=1)
        counts = np.bincount(assign, minlength=centroids.size)
        sums = np.bincount(assign, weights=values, minlength=centroids.size)
        centroids = np.where(counts > 0, sums / np.maximum(counts, 1), centroids)
    codes[keep] = np.argmin(np.abs(values[:, None] - centroids[None]), axis=1)
    return SharedWeights(codebook=centroids, codes=codes)


def huffman_lengths(counts: Array) -> Array:
    """Code lengths of an optimal prefix code for symbols with these frequencies.

    Parameters
    ----------
    counts : numpy.ndarray
        Nonnegative symbol frequencies, at least one positive. Symbols with count 0 get
        length 0.

    Returns
    -------
    numpy.ndarray
        Bits per symbol; ``sum(counts * lengths)`` is the minimal total length.

    References
    ----------
    Huffman, *A Method for the Construction of Minimum-Redundancy Codes*, Proc. IRE
    1952; used for deep compression by Han, Mao and Dally 2016, Section 4.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.huffman_lengths(np.array([1, 1, 2, 4])).tolist()
    [3, 3, 2, 1]
    """
    counts = _validation.array(counts, "counts", ndim=1)
    if np.any(counts < 0) or not np.any(counts > 0):
        raise ValueError("counts must be nonnegative with at least one positive")
    lengths = np.zeros(counts.size, dtype=np.int64)
    used = np.flatnonzero(counts > 0)
    if used.size == 1:
        lengths[used] = 1
        return lengths
    heap: list[tuple[float, int, list[int]]] = [(float(counts[i]), int(i), [int(i)]) for i in used]
    heapq.heapify(heap)
    while len(heap) > 1:
        c1, t1, s1 = heapq.heappop(heap)
        c2, t2, s2 = heapq.heappop(heap)
        lengths[s1 + s2] += 1
        heapq.heappush(heap, (c1 + c2, min(t1, t2), s1 + s2))
    return lengths
