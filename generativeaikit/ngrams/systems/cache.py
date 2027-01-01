r"""The cache language model (Kuhn and De Mori, 1990): recent words come back.

An n-gram model's probabilities are fixed after training, but a word used once in a
text is far more likely to be used again soon. A cache adds the frequencies of the
last few hundred words to any model.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import FloatArray, IntArray, LanguageModel
from generativeaikit.ngrams.systems.perplexity import log_probs

__all__ = ["cache_frequencies", "cache_probabilities"]


def cache_frequencies(ids: IntArray, cache_size: int) -> FloatArray:
    r"""How often each token occurs among the ``cache_size`` tokens before it.

    Parameters
    ----------
    ids
        The text, as token ids.
    cache_size
        How many previous tokens :math:`K` the cache holds. Near the start it
        holds as many as there are.

    Returns
    -------
    numpy.ndarray
        :math:`c_K(w_t) / \min(t, K)` for every position (0 at the first),
        shape ``(len(ids),)``.

    Examples
    --------
    >>> cache_frequencies(np.array([7, 7, 3, 7]), 2).tolist()
    [0.0, 1.0, 0.0, 0.5]
    """
    _validation.integer(cache_size, "cache_size", 1)
    arr = np.asarray(_validation.array(ids, "ids", ndim=1, kind="iu"), dtype=np.int64)
    pos = np.arange(len(arr))
    _, token = np.unique(arr, return_inverse=True)
    codes = token * len(arr) + pos  # occurrences sorted by token, then by position
    order = np.sort(codes)
    first = np.maximum(pos - cache_size, 0)
    count = np.searchsorted(order, codes) - np.searchsorted(order, token * len(arr) + first)
    return np.asarray(count / np.maximum(pos - first, 1), dtype=np.float64)


def cache_probabilities(
    model: LanguageModel,
    ids: IntArray,
    cache_size: int = 200,
    weight: float = 0.1,
    start: int | None = None,
) -> FloatArray:
    r"""Probability of each token under a model mixed with a cache of recent tokens.

    .. math::

       P(w_t \mid w_1 \dots w_{t-1}) = (1 - \lambda)\, P(w_t \mid h_t)
       + \lambda\, \frac{c_K(w_t)}{K},

    where :math:`c_K` counts the last :math:`K` tokens. Kuhn and De Mori kept one
    cache and one weight per part of speech; this is the version with a single
    cache.

    Parameters
    ----------
    model
        Any :class:`~generativeaikit.ngrams.core.base.LanguageModel`.
    ids
        The text to score, as token ids. The cache is filled from it.
    cache_size
        How many previous tokens :math:`K` the cache holds.
    weight
        The cache's share :math:`\lambda`, in ``[0, 1]``.
    start
        The first scored position, at least 1; defaults to ``model.order - 1``
        (1 for a unigram model, as the first token has an empty cache).

    Returns
    -------
    numpy.ndarray
        One probability per scored token. Its perplexity is
        ``np.exp(-np.log(p).mean())``.

    References
    ----------
    R. Kuhn and R. De Mori, "A cache-based natural language model for speech
    recognition", *IEEE Transactions on Pattern Analysis and Machine
    Intelligence* 12(6), 570-583 (1990).

    Examples
    --------
    >>> from generativeaikit.ngrams.systems.smoothing import uniform
    >>> cache_probabilities(uniform(4), np.array([2, 2, 1]), weight=0.5).tolist()
    [0.625, 0.125]
    """
    _validation.probability(weight, "weight")
    if start is None:
        start = max(model.order - 1, 1)
    _validation.integer(start, "start", 1)
    base = np.exp(log_probs(model, ids, start))
    cache = cache_frequencies(ids, cache_size)[start:]
    return np.asarray((1 - weight) * base + weight * cache, dtype=np.float64)
