"""Entropy patching for the Byte Latent Transformer (Pagnoni et al., 2024).

BLT groups raw bytes into variable-length *patches* and runs its large
transformer once per patch instead of once per token. A small byte-level
model decides where patches start: where the next byte is hard to predict.
With :math:`H(x_t)` the entropy of the next-byte distribution at position
:math:`t`, the global rule starts a patch at :math:`t` when

.. math::

   H(x_t) = -\\sum_{v=0}^{255} p(v \\mid x_{<t}) \\log_2 p(v \\mid x_{<t}) > \\theta_g,

and the relative rule when :math:`H(x_t) - H(x_{t-1}) > \\theta_r`. BLT uses
a small transformer; here a byte n-gram model with add-:math:`k` smoothing
and back-off to the longest seen context plays its part.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.tokens.core.base import Patches

__all__ = ["ByteNGram", "ContextLevel", "entropy_patches", "fit_byte_ngram"]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = IntArray = np.ndarray


def _context_keys(data: IntArray, k: int) -> IntArray:
    """Base-256 key of the ``k`` bytes before every position (``-1`` if too close to the start)."""
    keys = np.zeros(len(data), dtype=np.int64)
    for j in range(1, k + 1):
        shifted = np.zeros(len(data), dtype=np.int64)
        shifted[j:] = data[: len(data) - j]
        keys += shifted * 256 ** (j - 1)
    keys[: min(k, len(data))] = -1
    return keys


@dataclass(frozen=True)
class ContextLevel:
    """Counts for every seen context of one length, one level of a :class:`ByteNGram`.

    Attributes
    ----------
    contexts : numpy.ndarray
        Sorted unique base-256 context keys.
    entropy : numpy.ndarray
        Entropy in bits of each context's smoothed next-byte distribution.
    pairs : numpy.ndarray
        Sorted keys ``context * 256 + next`` of the seen (context, byte) pairs.
    counts : numpy.ndarray
        Count of each pair.
    totals : numpy.ndarray
        Count of each context.
    """

    contexts: IntArray
    entropy: FloatArray
    pairs: IntArray
    counts: IntArray
    totals: IntArray


@dataclass(frozen=True)
class ByteNGram:
    """A byte n-gram model with add-``k`` smoothing and back-off.

    Built by :func:`fit_byte_ngram`. A context of the last ``order - 1``
    bytes is used when it was seen in training; otherwise the model backs off
    to shorter contexts, down to the unigram.

    Attributes
    ----------
    order
        ``n`` of the n-gram (``order - 1`` context bytes at most).
    smoothing
        The pseudo-count ``k`` added to each of the 256 bytes.
    """

    order: int
    smoothing: float
    _levels: tuple[ContextLevel, ...] = field(repr=False, compare=False)

    def _level_of(self, keys_by_k: list[IntArray]) -> tuple[IntArray, IntArray]:
        """For each position, the longest seen context length and its index in that level."""
        n = len(keys_by_k[0])
        level = np.zeros(n, dtype=np.int64)
        index = np.zeros(n, dtype=np.int64)
        for k, (lv, keys) in enumerate(zip(self._levels, keys_by_k, strict=True)):
            pos = np.searchsorted(lv.contexts, keys).clip(max=len(lv.contexts) - 1)
            seen = (keys >= 0) & (lv.contexts[pos] == keys)
            level[seen] = k
            index[seen] = pos[seen]
        return level, index

    def entropies(self, data: bytes) -> FloatArray:
        """Next-byte entropy in bits at every position of ``data``.

        Parameters
        ----------
        data
            The bytes to score.

        Returns
        -------
        numpy.ndarray
            Shape ``(len(data),)``, between 0 and 8 bits. Entry ``t`` is the uncertainty about byte
            ``t`` given the bytes before it.

        Examples
        --------
        >>> m = fit_byte_ngram(b"ab" * 200, order=2, smoothing=0.01)
        >>> h = m.entropies(b"abab")
        >>> bool(h[0] > h[1])
        True
        """
        x = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        keys = [_context_keys(x, k) for k in range(self.order)]
        level, index = self._level_of(keys)
        out = np.zeros(len(x))
        for k, lv in enumerate(self._levels):
            sel = level == k
            out[sel] = lv.entropy[index[sel]]
        return out

    def next_byte_probs(self, context: bytes) -> FloatArray:
        """The smoothed next-byte distribution after ``context``.

        Parameters
        ----------
        context
            The preceding bytes; only the last ``order - 1`` matter, and it may be empty.

        Returns
        -------
        numpy.ndarray
            Shape ``(256,)``, the probability of each byte value.

        Examples
        --------
        >>> p = fit_byte_ngram(b"abababab", order=2).next_byte_probs(b"a")
        >>> int(p.argmax()) == ord("b"), bool(abs(p.sum() - 1) < 1e-12)
        (True, True)
        """
        x = np.frombuffer(context + b"\x00", dtype=np.uint8).astype(np.int64)
        keys = [_context_keys(x, k)[-1:] for k in range(self.order)]
        level, index = self._level_of(keys)
        lv = self._levels[int(level[0])]
        ctx = int(lv.contexts[index[0]])
        lo, hi = np.searchsorted(lv.pairs, [ctx * 256, ctx * 256 + 256])
        p = np.full(256, self.smoothing)
        p[lv.pairs[lo:hi] - ctx * 256] += lv.counts[lo:hi]
        probs: FloatArray = p / p.sum()
        return probs


def _entropy(counts: IntArray, owner: IntArray, totals: IntArray, a: float) -> FloatArray:
    """Entropy (bits) of add-``a`` distributions from sparse counts grouped by ``owner``."""
    denom = totals + 256 * a
    p = (counts + a) / denom[owner]
    h = np.zeros(len(totals))
    np.add.at(h, owner, -p * np.log2(p))
    seen = np.bincount(owner, minlength=len(totals))
    q = a / denom
    return np.asarray(h - (256 - seen) * q * np.log2(q))


def fit_byte_ngram(data: bytes, order: int = 3, smoothing: float = 0.1) -> ByteNGram:
    """Count every byte n-gram of ``data`` up to ``order`` and precompute entropies.

    Counts are sparse: one ``np.unique`` over ``context * 256 + next`` per
    context length, so an order-4 model costs memory in proportion to the
    data, not to :math:`256^4`.

    Parameters
    ----------
    data
        Training bytes (non-empty).
    order
        ``n`` (1 is a unigram model).
    smoothing
        Pseudo-count added to all 256 next bytes, positive.

    Returns
    -------
    ByteNGram
        The fitted model.

    Examples
    --------
    >>> fit_byte_ngram(b"to be or not to be").order
    3
    """
    _validation.integer(order, "order", minimum=1)
    _validation.positive(smoothing, "smoothing")
    if not data:
        raise ValueError("data must be non-empty")
    if order > 7:
        raise ValueError("order must be at most 7 (contexts are 64-bit keys)")
    x = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    levels = []
    for k in range(order):
        keys = _context_keys(x, k)
        ok = keys >= 0
        pairs, counts = np.unique(keys[ok] * 256 + x[ok], return_counts=True)
        contexts, owner = np.unique(pairs // 256, return_inverse=True)
        totals = np.bincount(owner, weights=counts).astype(np.int64)
        levels.append(
            ContextLevel(
                contexts, _entropy(counts, owner, totals, smoothing), pairs, counts, totals
            )
        )
    return ByteNGram(order, float(smoothing), tuple(levels))


def entropy_patches(
    model: ByteNGram, data: bytes, threshold: float, relative: bool = False
) -> Patches:
    """Cut ``data`` into patches where the next-byte entropy is high.

    Parameters
    ----------
    model
        The entropy model.
    data
        Bytes to patch.
    threshold
        :math:`\\theta_g` in bits (global rule) or :math:`\\theta_r`
        (relative rule).
    relative
        Use the rise :math:`H(x_t) - H(x_{t-1})` instead of :math:`H(x_t)`.

    Returns
    -------
    generativeaikit.tokens.core.base.Patches
        Patch starts (position 0 always starts one) and the entropies.

    References
    ----------
    A. Pagnoni et al., "Byte Latent Transformer: patches scale better than
    tokens", arXiv:2412.09871 (2024); *ACL* 2025.

    Examples
    --------
    >>> m = fit_byte_ngram(b"the cat the hat the bat " * 20)
    >>> p = entropy_patches(m, b"the cat the bat", threshold=1.0)
    >>> b"".join(p.split(b"the cat the bat"))
    b'the cat the bat'
    """
    h = model.entropies(data)
    score = np.diff(h, prepend=np.inf) if relative else h
    cut = score > threshold
    if len(cut):
        cut[0] = True
    return Patches(np.flatnonzero(cut).astype(np.int64), h, len(data))
