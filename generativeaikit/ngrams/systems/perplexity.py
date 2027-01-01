r"""Perplexity, the standard score of a language model (Jelinek, Mercer, Bahl and Baker, 1977).

The perplexity of a model on a test stream :math:`w_1 \dots w_T` is the
exponential of its per-token cross-entropy,

.. math::

   \mathrm{PP} = \exp\Bigl(-\frac{1}{T} \sum_t \ln P(w_t \mid h_t)\Bigr),

the size of a uniform vocabulary that would be as hard to predict.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.ngrams.core.base import FloatArray, IntArray, LanguageModel
from generativeaikit.ngrams.systems.counts import windows

__all__ = ["cross_entropy", "log_probs", "normalized_perplexity", "perplexity", "vocabulary_scores"]


def log_probs(model: LanguageModel, ids: IntArray, start: int | None = None) -> FloatArray:
    r"""Return :math:`\ln P(w_t \mid h_t)` for every position ``t >= start``.

    Parameters
    ----------
    model
        Any :class:`~generativeaikit.ngrams.core.base.LanguageModel`.
    ids
        The test token ids.
    start
        The first scored position; defaults to ``model.order - 1``, the first
        position with a full history. Pass the same ``start`` to compare models
        of different orders on the same tokens.

    Returns
    -------
    numpy.ndarray
        One natural-log probability per scored token (``-inf`` where the model
        gives probability 0).

    References
    ----------
    F. Jelinek, R. L. Mercer, L. R. Bahl and J. K. Baker, "Perplexity -- a
    measure of the difficulty of speech recognition tasks", *J. Acoust. Soc.
    Am.* 62, S63 (1977).
    """
    _validation.array(ids, "ids", ndim=1, kind="iu")
    k = model.order - 1
    if start is None:
        start = k
    _validation.integer(start, "start", k)
    if start >= len(ids):
        raise ValueError("start must leave at least one token to score")
    rows = windows(np.asarray(ids, dtype=np.int64), k + 1)[start - k :]
    with np.errstate(divide="ignore"):
        return np.log(model.prob(rows[:, :k], rows[:, k]))


def cross_entropy(model: LanguageModel, ids: IntArray, start: int | None = None) -> float:
    r"""Mean cross-entropy in bits per token; see :func:`log_probs` for the arguments.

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
    float
        The mean of :math:`-\log_2 P(w_t \mid h_t)`; ``inf`` if any scored token has
        probability 0.
    """
    return float(-log_probs(model, ids, start).mean() / np.log(2))


def perplexity(model: LanguageModel, ids: IntArray, start: int | None = None) -> float:
    """Perplexity of ``model`` on ``ids``: ``2 ** cross_entropy``; see :func:`log_probs`.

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
    float
        The perplexity: :math:`V` for a uniform guess, 1 for a perfect model, and
        ``inf`` if any scored token has probability 0.

    Examples
    --------
    >>> from generativeaikit.ngrams import NGramModel
    >>> uniform = NGramModel("uniform", vocab_size=27, levels=())
    >>> round(perplexity(uniform, np.arange(27)), 6)
    27.0
    """
    return float(np.exp(-log_probs(model, ids, start).mean()))


def vocabulary_scores(model: LanguageModel, contexts: IntArray) -> Iterator[tuple[int, FloatArray]]:
    """Yield ``(start, scores)``: ``scores[j, w]`` scores ``w`` after ``contexts[start + j]``.

    Scores every vocabulary word for a few hundred contexts at a time, so
    memory stays bounded for large vocabularies.

    Parameters
    ----------
    model
        Any :class:`~generativeaikit.ngrams.core.base.LanguageModel`.
    contexts
        The histories, one per row, shape ``(m, order - 1)``.

    Yields
    ------
    tuple
        The index of the block's first context, and its scores with one row per
        context and one column per word.

    Examples
    --------
    >>> from generativeaikit.ngrams import NGramModel
    >>> [(i, s.shape) for i, s in vocabulary_scores(NGramModel("u", 3, ()), np.zeros((2, 0)))]
    [(0, (2, 3))]
    """
    V = model.vocab_size
    chunk = max(1, 2**18 // V)
    for i in range(0, len(contexts), chunk):
        ctx = np.repeat(contexts[i : i + chunk], V, 0)
        scores = model.prob(ctx, np.tile(np.arange(V), len(ctx) // V))
        yield i, scores.reshape(-1, V)


def normalized_perplexity(
    model: LanguageModel,
    ids: IntArray,
    start: int | None = None,
    max_positions: int = 2000,
    seed: int = DEFAULT_SEED,
) -> float:
    """Perplexity after renormalizing the model's scores over the whole vocabulary.

    For models whose scores do not sum to 1, such as stupid backoff, the
    score of the true token is divided by the sum of the scores of every
    token, at up to ``max_positions`` randomly chosen positions.

    Parameters
    ----------
    model
        Any :class:`~generativeaikit.ngrams.core.base.LanguageModel`.
    ids
        The test token ids.
    start
        The first scored position; defaults to ``model.order - 1``, the first
        position with a full history.
    max_positions
        The most positions to score; longer texts are sampled.
    seed
        Seed of the choice of positions.

    Returns
    -------
    float
        The perplexity of the renormalized scores.

    Examples
    --------
    >>> from generativeaikit.ngrams import NGramModel, ModelLevel
    >>> level = ModelLevel(1, np.array([0]), np.array([2.0]), np.array([0]), np.array([2.0]))
    >>> unnormalized = NGramModel("x", 2, (level,), backoff=True)  # scores 2 and 1
    >>> round(normalized_perplexity(unnormalized, np.array([0, 1])), 6)
    2.12132
    """
    _validation.integer(max_positions, "max_positions", 1)
    _validation.seed(seed)
    _validation.array(ids, "ids", ndim=1, kind="iu")
    k = model.order - 1
    first = k if start is None else start
    _validation.integer(first, "start", k)
    if first >= len(ids):
        raise ValueError("start must leave at least one token to score")
    rows = windows(np.asarray(ids, dtype=np.int64), k + 1)[first - k :]
    if len(rows) > max_positions:
        pick = np.random.default_rng(seed).choice(len(rows), max_positions, replace=False)
        rows = rows[np.sort(pick)]
    total = np.zeros(len(rows))
    for i, scores in vocabulary_scores(model, rows[:, :k]):
        total[i : i + len(scores)] = scores.sum(axis=1)
    return float(np.exp(-np.mean(np.log(model.prob(rows[:, :k], rows[:, k]) / total))))
