r"""Word association norms from mutual information (Church and Hanks, 1990).

Church and Hanks scored an ordered pair :math:`(x, y)`, with :math:`y`
within a few words after :math:`x`, by the association ratio

.. math::

   I(x, y) = \log_2 \frac{P(x, y)}{P(x)\,P(y)} = \log_2 \frac{N f(x, y)}{f(x) f(y)},

pointwise mutual information. High scores pick out collocations and
idioms; the measure is unstable for rare words, so pairs seen fewer than
``min_count`` times are dropped.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import Collocations, IntArray

__all__ = ["association_ratios"]


def association_ratios(
    ids: IntArray, vocab_size: int, window: int = 5, min_count: int = 3
) -> Collocations:
    r"""Score every ordered pair seen at least ``min_count`` times within ``window`` words.

    Parameters
    ----------
    ids
        Token ids in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size.
    window
        ``y`` counts as following ``x`` when it is 1 to ``window - 1`` tokens
        later (Church and Hanks used 5).
    min_count
        Minimum :math:`f(x, y)` kept.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.Collocations
        Pairs sorted by decreasing association ratio (ties by count).

    References
    ----------
    K. W. Church and P. Hanks, "Word association norms, mutual information,
    and lexicography", *Computational Linguistics* 16(1), 22-29 (1990).

    Examples
    --------
    >>> col = association_ratios(np.array([0, 1, 2, 3] * 3), 4, window=2, min_count=2)
    >>> col.pairs.tolist(), col.counts.tolist(), col.pmi.round(3).tolist()
    ([[0, 1], [1, 2], [2, 3], [3, 0]], [3, 3, 3, 2], [2.0, 2.0, 2.0, 1.415])
    """
    arr = _validation.array(ids, "ids", ndim=1, kind="iu").astype(np.int64)
    _validation.integer(vocab_size, "vocab_size", 1)
    _validation.integer(window, "window", 2)
    _validation.integer(min_count, "min_count", 1)
    if arr.size and (np.min(arr) < 0 or np.max(arr) >= vocab_size):
        raise ValueError(f"ids must lie in [0, {vocab_size})")
    codes = np.concatenate(
        [arr[:-d] * vocab_size + arr[d:] for d in range(1, window) if d < len(arr)]
        or [np.zeros(0, dtype=np.int64)]
    )
    keys, counts = np.unique(codes, return_counts=True)
    keep = counts >= min_count
    keys, counts = keys[keep], counts[keep]
    f = np.bincount(arr, minlength=vocab_size)
    x, y = keys // vocab_size, keys % vocab_size
    pmi = np.log2(len(arr) * counts / (f[x] * f[y])) if keys.size else np.zeros(0)
    order = np.lexsort((-counts, -pmi))
    pairs = np.stack([x, y], axis=1)[order].astype(np.int64)
    return Collocations(pairs, counts[order].astype(np.int64), pmi[order].astype(np.float64))
