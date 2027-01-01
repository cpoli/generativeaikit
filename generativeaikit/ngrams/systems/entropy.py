r"""The entropy of English (Shannon, 1951): n-gram entropies and bounds from guessing ranks.

Shannon estimated the entropy of English two ways. The n-gram entropies
:math:`F_N = H_N - H_{N-1}` fall as longer contexts are allowed. For long
contexts he had people guess the next letter and recorded how many guesses
they needed; the frequencies :math:`q_i` of needing ``i`` guesses bound the
entropy from both sides. Here a smoothed n-gram model plays the human.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import EntropyBounds, FloatArray, IntArray, LanguageModel
from generativeaikit.ngrams.systems.counts import count_ngrams, windows
from generativeaikit.ngrams.systems.perplexity import vocabulary_scores

__all__ = ["ngram_entropies", "prediction_ranks", "shannon_bounds"]


def ngram_entropies(ids: IntArray, vocab_size: int, max_order: int) -> FloatArray:
    r"""Shannon's :math:`F_0, F_1, \dots, F_N` in bits per symbol.

    :math:`F_0 = \log_2 V` and :math:`F_N = H_N - H_{N-1}`, where :math:`H_N`
    is the entropy of the empirical ``N``-gram distribution, the
    conditional entropy of a symbol given the ``N - 1`` before it.

    Parameters
    ----------
    ids
        The symbol stream, ids in ``[0, vocab_size)``.
    vocab_size
        The number of symbols :math:`V` (27 for Shannon's letters and space).
    max_order
        The largest block length :math:`N`.

    Returns
    -------
    numpy.ndarray
        ``(max_order + 1,)``, the values :math:`F_0` to :math:`F_N` in bits.

    References
    ----------
    C. E. Shannon, "Prediction and entropy of printed English", *Bell System
    Technical Journal* 30(1), 50-64 (1951), doi:10.1002/j.1538-7305.1951.tb01366.x.

    Examples
    --------
    A cycle is unpredictable alone but almost certain given the last symbol:

    >>> ngram_entropies(np.array([0, 1, 2] * 8 + [0]), 4, 2).round(3).tolist()
    [2.0, 1.583, 0.002]
    """
    counts = count_ngrams(ids, max_order, vocab_size)
    H = [0.0]
    for table in counts.tables:
        p = table.counts / table.total
        H.append(float(-(p * np.log2(p)).sum()))
    F = [np.log2(vocab_size)] + [b - a for a, b in zip(H, H[1:], strict=False)]
    return np.array(F, dtype=np.float64)


def prediction_ranks(model: LanguageModel, ids: IntArray, start: int | None = None) -> IntArray:
    """The 1-based rank of each true token in the model's sorted guesses.

    Rank 1 means the model's most probable word was right. Ties count in the
    model's favour (rank is 1 plus the number of strictly better words).

    Parameters
    ----------
    model
        Any :class:`~generativeaikit.ngrams.core.base.LanguageModel`.
    ids
        The test token ids.
    start
        The first scored position; defaults to ``model.order - 1``, the first
        position with a full history.

    Returns
    -------
    numpy.ndarray
        One rank in ``[1, model.vocab_size]`` per scored token.

    Examples
    --------
    >>> from generativeaikit.ngrams import maximum_likelihood
    >>> model = maximum_likelihood(np.array([0, 1, 0, 2, 0, 1]), 3, 2)
    >>> prediction_ranks(model, np.array([0, 1, 0, 2])).tolist()
    [1, 1, 2]
    """
    _validation.array(ids, "ids", ndim=1, kind="iu")
    k = model.order - 1
    first = k if start is None else start
    _validation.integer(first, "start", k)
    if first >= len(ids):
        raise ValueError("start must leave at least one token to score")
    rows = windows(np.asarray(ids, dtype=np.int64), k + 1)[first - k :]
    ranks = np.empty(len(rows), dtype=np.int64)
    for i, scores in vocabulary_scores(model, rows[:, :k]):
        true = scores[np.arange(len(scores)), rows[i : i + len(scores), k]]
        ranks[i : i + len(scores)] = 1 + (scores > true[:, None]).sum(axis=1)
    return ranks


def shannon_bounds(ranks: IntArray, vocab_size: int) -> EntropyBounds:
    r"""Shannon's upper and lower entropy bounds from guessing ranks.

    .. math::

       \sum_i i\,(q_i - q_{i+1}) \log_2 i \;\le\; H \;\le\; -\sum_i q_i \log_2 q_i,

    with :math:`q_i` the fraction of symbols that needed ``i`` guesses. The
    bounds assume :math:`q_1 \ge q_2 \ge \dots`, which holds for a good
    predictor on enough text.

    Parameters
    ----------
    ranks
        The 1-based guess at which each symbol was found, as from
        :func:`prediction_ranks`.
    vocab_size
        The number of symbols, the largest rank possible.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.EntropyBounds
        The bounds in bits per symbol, and the :math:`q_i`.

    References
    ----------
    C. E. Shannon, "Prediction and entropy of printed English", *Bell System
    Technical Journal* 30(1), 50-64 (1951), doi:10.1002/j.1538-7305.1951.tb01366.x.

    Examples
    --------
    >>> b = shannon_bounds(np.array([1, 1, 2, 1]), 2)
    >>> b.rank_frequencies.tolist(), round(b.upper, 4), round(b.lower, 4)
    ([0.75, 0.25], 0.8113, 0.5)
    """
    _validation.integer(vocab_size, "vocab_size", 1)
    r = _validation.array(ranks, "ranks", ndim=1, kind="iu")
    if r.size == 0 or r.min() < 1 or r.max() > vocab_size:
        raise ValueError(f"ranks must be a non-empty array in [1, {vocab_size}]")
    q = np.bincount(r.astype(np.int64), minlength=vocab_size + 1)[1:] / r.size
    nz = q[q > 0]
    i = np.arange(1, vocab_size + 1)
    lower = float((i * (q - np.append(q[1:], 0.0)) * np.log2(i)).sum())
    return EntropyBounds(q.astype(np.float64), float(-(nz * np.log2(nz)).sum()), lower)
