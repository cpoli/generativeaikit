r"""Smoothing: how count-based n-gram models give probability to what they never saw.

Every function fits an :class:`~generativeaikit.ngrams.core.base.NGramModel` from
token ids. Interpolated models (additive, Jelinek-Mercer, Kneser-Ney) add a
weighted lower-order estimate to every n-gram; back-off models (Good-Turing,
Katz, stupid backoff) use the lower order only for n-grams they never saw.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import (
    FloatArray,
    GoodTuringEstimate,
    IntArray,
    ModelLevel,
    NGramCounts,
    NGramModel,
    NGramTable,
    SmoothingComparison,
)
from generativeaikit.ngrams.systems.counts import (
    context_lookup,
    context_stats,
    continuation_table,
    count_ngrams,
    encode_ngrams,
    lookup,
    windows,
)
from generativeaikit.ngrams.systems.perplexity import perplexity

__all__ = [
    "SMOOTHING_METHODS",
    "absolute_discounting",
    "additive",
    "compare_smoothing",
    "decode_ngrams",
    "good_turing",
    "good_turing_model",
    "jelinek_mercer",
    "katz",
    "kneser_ney",
    "kneser_ney_discounts",
    "maximum_likelihood",
    "stupid_backoff",
    "uniform",
    "witten_bell",
]


def decode_ngrams(keys: IntArray, n: int, vocab_size: int) -> IntArray:
    """Invert :func:`~generativeaikit.ngrams.systems.counts.encode_ngrams`: codes to ``(m, n)``
    rows.

    Parameters
    ----------
    keys
        The codes, shape ``(m,)``.
    n
        The n-gram length.
    vocab_size
        Vocabulary size used to encode them.

    Returns
    -------
    numpy.ndarray
        ``(m, n)`` token ids, one n-gram per row.

    Examples
    --------
    >>> decode_ngrams(np.array([12, 3]), 2, 10).tolist()
    [[1, 2], [0, 3]]
    """
    powers = vocab_size ** np.arange(n - 1, -1, -1, dtype=np.int64)
    out: IntArray = (np.asarray(keys, dtype=np.int64)[:, None] // powers) % vocab_size
    return out


def _context_totals(table: NGramTable, vocab_size: int) -> tuple[IntArray, IntArray, IntArray]:
    """Context codes, their totals, and each n-gram's context total (aligned with ``table``)."""
    stats = context_stats(table, vocab_size)
    return stats.keys, stats.totals, np.repeat(stats.totals, stats.types)


def _per_context(table: NGramTable, vocab_size: int, values: FloatArray) -> FloatArray:
    """Sum ``values`` (aligned with ``table.keys``) over each context."""
    _, start = np.unique(table.keys // vocab_size, return_index=True)
    return np.add.reduceat(values, start) if start.size else np.zeros(0)


def uniform(vocab_size: int) -> NGramModel:
    """The uniform model, :math:`P(w) = 1/V`: perplexity exactly :math:`V`.

    Parameters
    ----------
    vocab_size
        Vocabulary size ``V``.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The model, of order 1.

    Examples
    --------
    >>> uniform(4).prob(np.zeros((1, 0), dtype=np.int64), np.array([2])).tolist()
    [0.25]
    """
    _validation.integer(vocab_size, "vocab_size", 1)
    return NGramModel("uniform", vocab_size, ())


def maximum_likelihood(ids: IntArray, vocab_size: int, order: int) -> NGramModel:
    r"""Relative frequencies :math:`c(hw)/c(h)`, falling to a shorter history only for unseen ones.

    A context that was seen gives probability 0 to every word it was never
    followed by, so the perplexity on new text is usually infinite; sampling
    from it is Shannon's (1948) "book" method of producing approximations to
    English.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The fitted model.

    Examples
    --------
    >>> model = maximum_likelihood(np.array([0, 1, 0, 2]), 3, 2)
    >>> model.prob(np.array([[0], [0], [2]]), np.array([1, 0, 0])).tolist()
    [0.5, 0.0, 0.5]
    """
    counts = count_ngrams(ids, order, vocab_size)
    levels = []
    for n in range(1, order + 1):
        table = counts.tables[n - 1]
        ctx, _, per_gram = _context_totals(table, vocab_size)
        levels.append(ModelLevel(n, table.keys, table.counts / per_gram, ctx, np.zeros(ctx.size)))
    return NGramModel("maximum likelihood", vocab_size, tuple(levels))


def additive(ids: IntArray, vocab_size: int, order: int, k: float = 1.0) -> NGramModel:
    r"""Additive smoothing: :math:`P(w \mid h) = (c(hw) + k) / (c(h) + kV)`.

    ``k = 1`` is Laplace's rule of succession; Chen and Goodman (1996) found
    every fixed ``k`` far worse than the methods that use lower orders.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.
    k
        The count added to every possible n-gram.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The fitted model.

    Examples
    --------
    >>> model = additive(np.array([0, 1, 0, 1]), 3, 2)
    >>> model.prob(np.array([[0], [0]]), np.array([1, 2])).round(4).tolist()
    [0.6, 0.2]
    """
    _validation.positive(k, "k")
    table = count_ngrams(ids, order, vocab_size).tables[-1]
    ctx, totals, per_gram = _context_totals(table, vocab_size)
    level = ModelLevel(
        order,
        table.keys,
        table.counts / (per_gram + k * vocab_size),
        ctx,
        np.asarray(k * vocab_size / (totals + k * vocab_size), dtype=np.float64),
    )
    return NGramModel(f"add-{k:g}", vocab_size, (level,))


def good_turing(counts: IntArray, confidence: float = 1.96) -> GoodTuringEstimate:
    r"""Simple Good-Turing estimation of adjusted counts.

    Turing's estimate :math:`r^* = (r + 1) N_{r+1} / N_r` is used while it
    differs from the smoothed estimate by more than ``confidence`` standard
    deviations; from then on the smoothed :math:`N_r` from a log-log line
    through :math:`Z_r = N_r / \tfrac12 (r_{\text{next}} - r_{\text{prev}})` is
    used. Unseen types get :math:`p_0 = N_1 / N` in total.

    Parameters
    ----------
    counts
        The count of every seen type (positive integers).
    confidence
        The switching threshold, in standard deviations.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.GoodTuringEstimate
        The adjusted count of every observed count, and the unseen mass ``p0``.

    Raises
    ------
    ValueError
        No type was seen exactly once (``p0`` would be 0) or fewer than two
        distinct counts occur (no line can be fitted).

    References
    ----------
    I. J. Good, "The population frequencies of species and the estimation of
    population parameters", *Biometrika* 40(3-4), 237-264 (1953). W. A. Gale and
    G. Sampson, "Good-Turing frequency estimation without tears", *J.
    Quantitative Linguistics* 2(3), 217-237 (1995).

    Examples
    --------
    >>> est = good_turing(np.array([1, 1, 1, 2, 2, 3]))
    >>> round(est.p0, 4)
    0.3
    """
    arr = _validation.array(counts, "counts", ndim=1, kind="iu")
    _validation.positive(confidence, "confidence")
    if arr.size == 0 or arr.min() < 1:
        raise ValueError("counts must be positive")
    r, n_r = np.unique(arr.astype(np.int64), return_counts=True)
    if r[0] != 1:
        raise ValueError("Good-Turing needs at least one type seen exactly once")
    if r.size < 2:
        raise ValueError("Good-Turing needs at least two distinct counts")
    N = int((r * n_r).sum())
    prev = np.concatenate([[0], r[:-1]])
    nxt = np.concatenate([r[1:], [2 * r[-1] - prev[-1]]])
    z = n_r / (0.5 * (nxt - prev))
    slope, intercept = np.polyfit(np.log(r), np.log(z), 1)

    def smoothed(x: FloatArray) -> FloatArray:
        return np.asarray(np.exp(intercept + slope * np.log(x)), dtype=np.float64)

    rf = r.astype(np.float64)
    lgt = (rf + 1) * smoothed(rf + 1) / smoothed(rf)
    n_next = np.where(np.isin(r + 1, r), n_r[np.minimum(np.searchsorted(r, r + 1), r.size - 1)], 0)
    turing = (r + 1) * n_next / n_r
    spread = confidence * np.sqrt((r + 1) ** 2 * n_next / n_r**2 * (1 + n_next / n_r))
    use_turing = (n_next > 0) & (np.abs(turing - lgt) > spread)
    use_turing &= np.cumprod(use_turing).astype(bool)  # once switched, stay smoothed
    r_star = np.where(use_turing, turing, lgt)
    p0 = float(n_r[0] / N)
    r_star = r_star * (1 - p0) * N / float((n_r * r_star).sum())
    return GoodTuringEstimate(r, n_r, r_star, p0, float(slope), float(intercept))


def good_turing_model(ids: IntArray, vocab_size: int, order: int) -> NGramModel:
    r"""Good-Turing at one order: seen n-grams get :math:`r^*/c(h)`, unseen ones share the rest.

    Each context :math:`h` gives its seen continuations
    :math:`\min(r^*, r) / c(h)` (Simple Good-Turing on the counts of all
    order-n n-grams) and spreads what is left uniformly over the words it never
    saw. No lower order is used, which is why Katz's back-off was needed.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The fitted model.

    Examples
    --------
    >>> ids = np.array([0, 1, 0, 1, 0, 2, 1, 1, 2, 0])
    >>> model = good_turing_model(ids, 3, 2)
    >>> h = np.zeros((3, 1), dtype=np.int64)
    >>> round(float(model.prob(h, np.arange(3)).sum()), 10)
    1.0
    """
    table = count_ngrams(ids, order, vocab_size).tables[-1]
    est = good_turing(table.counts)
    r_star = np.minimum(est.r_star[np.searchsorted(est.r, table.counts)], table.counts)
    ctx, _, per_gram = _context_totals(table, vocab_size)
    values = r_star / per_gram
    left = np.maximum(1.0 - _per_context(table, vocab_size, values), 0.0)
    unseen = vocab_size - context_stats(table, vocab_size).types
    alpha = np.where(unseen > 0, left * vocab_size / np.maximum(unseen, 1), 0.0)
    return NGramModel(
        "Good-Turing", vocab_size, (ModelLevel(order, table.keys, values, ctx, alpha),), True
    )


def _ml_terms(counts: NGramCounts, rows: IntArray) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Maximum-likelihood :math:`c(hw)/c(h)` of every order for each row, and availability."""
    V = counts.vocab_size
    N = counts.order
    p = np.zeros((N, len(rows)))
    avail = np.zeros((N, len(rows)), dtype=bool)
    for n in range(1, N + 1):
        table = counts.tables[n - 1]
        grams = rows[:, N - n :]
        c = lookup(table, encode_ngrams(grams, V))
        totals = context_lookup(context_stats(table, V), encode_ngrams(grams[:, :-1], V))[0]
        avail[n - 1] = totals > 0
        p[n - 1] = np.where(avail[n - 1], c / np.maximum(totals, 1), 0.0)
    return p, avail


def jelinek_mercer(
    ids: IntArray, heldout: IntArray, vocab_size: int, order: int, iterations: int = 20
) -> NGramModel:
    r"""Jelinek-Mercer interpolation with weights fitted by EM on held-out data.

    .. math::

       P_n(w \mid h) = \lambda_n \frac{c(hw)}{c(h)} + (1 - \lambda_n) P_{n-1}(w \mid h'),

    with :math:`P_0 = 1/V` and the level skipped when :math:`c(h) = 0`. Counts
    come from ``ids`` and the :math:`\lambda_n` maximize the likelihood of
    ``heldout``. Jelinek and Mercer let :math:`\lambda` depend on buckets of
    :math:`c(h)`; here there is one :math:`\lambda` per order.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    heldout
        Held-out token ids that fit the weights; keep them out of ``ids``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.
    iterations
        Number of EM updates of the weights.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The fitted model.

    References
    ----------
    F. Jelinek and R. L. Mercer, "Interpolated estimation of Markov source
    parameters from sparse data", in *Pattern Recognition in Practice*,
    E. S. Gelsema and L. N. Kanal (eds.), North-Holland, 381-397 (1980).

    Examples
    --------
    >>> ids = np.array([0, 1, 2] * 20)
    >>> model = jelinek_mercer(ids, np.array([0, 1, 2, 0, 2]), 3, 2)
    >>> bool(model.levels[1].weights[0] < 0.5)
    True
    """
    _validation.integer(iterations, "iterations", 1)
    counts = count_ngrams(ids, order, vocab_size)
    held = _validation.array(heldout, "heldout", ndim=1, kind="iu")
    rows = windows(np.asarray(held, dtype=np.int64), order)
    if len(rows) == 0:
        raise ValueError("heldout must have at least `order` tokens")
    P, avail = _ml_terms(counts, rows)
    lam = np.full(order, 0.5)
    for _ in range(iterations):
        levels = np.empty((order + 1, len(rows)))  # levels[n] = recursive p_n
        levels[0] = 1.0 / vocab_size
        for n in range(1, order + 1):
            mixed = lam[n - 1] * P[n - 1] + (1 - lam[n - 1]) * levels[n - 1]
            levels[n] = np.where(avail[n - 1], mixed, levels[n - 1])
        above = np.ones(len(rows))  # product of (1 - lambda_m) over available m > n
        new = lam.copy()
        for n in range(order, 0, -1):
            a = avail[n - 1]
            generated = (lam[n - 1] * P[n - 1] * above / levels[order])[a].sum()
            reached = (levels[n] * above / levels[order])[a].sum()
            if reached > 0:
                new[n - 1] = generated / reached
            above = np.where(a, above * (1 - lam[n - 1]), above)
        lam = new
    out = []
    for n in range(1, order + 1):
        table = counts.tables[n - 1]
        ctx, _, per_gram = _context_totals(table, vocab_size)
        out.append(
            ModelLevel(
                n,
                table.keys,
                lam[n - 1] * table.counts / per_gram,
                ctx,
                np.full(ctx.size, 1 - lam[n - 1]),
            )
        )
    return NGramModel("Jelinek-Mercer", vocab_size, tuple(out))


def _katz_discounts(table: NGramTable, k: int) -> FloatArray:
    """Katz's discount ratio :math:`d_r` for r = 0..k (index r); ``d_0`` is unused."""
    n = table.counts_of_counts(k + 1).astype(np.float64)
    d = np.ones(k + 1)
    if n[1] == 0:
        return d
    big = (k + 1) * n[k + 1] / n[1]
    for r in range(1, k + 1):
        star = (r + 1) * n[r + 1] / n[r] if n[r] > 0 else 0.0
        ratio = (star / r - big) / (1 - big) if big < 1 else 0.0
        d[r] = ratio if 0 < ratio < 1 else (r - 0.5) / r
    return d


def katz(ids: IntArray, vocab_size: int, order: int, k: int = 5) -> NGramModel:
    r"""Katz back-off with Good-Turing discounts for counts up to ``k``.

    .. math::

       P(w \mid h) = \begin{cases} d_r\, r / c(h) & r = c(hw) > 0, \\
       \alpha(h)\, P(w \mid h') & r = 0, \end{cases}
       \qquad d_r = \frac{r^*/r - (k+1) N_{k+1}/N_1}{1 - (k+1) N_{k+1}/N_1},

    with :math:`d_r = 1` for :math:`r > k` and :math:`\alpha(h)` chosen so each
    distribution sums to 1. The unigram level backs off to the uniform
    distribution. Where the Good-Turing ratio is outside :math:`(0, 1)` (too
    few counts), :math:`d_r` falls back to absolute discounting by 0.5, and so
    does every n-gram of a context whose n-grams were all seen more than
    ``k`` times (it would otherwise leave nothing for unseen words).

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.
    k
        The largest count that is discounted; larger ones are trusted.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The fitted model.

    References
    ----------
    S. M. Katz, "Estimation of probabilities from sparse data for the language
    model component of a speech recognizer", *IEEE Trans. Acoustics, Speech,
    and Signal Processing* 35(3), 400-401 (1987).

    Examples
    --------
    >>> ids = np.array([0, 1, 0, 1, 0, 2, 1, 1, 2, 0, 3, 1])
    >>> model = katz(ids, 4, 2)
    >>> h = np.full((4, 1), 2)
    >>> round(float(model.prob(h, np.arange(4)).sum()), 10)
    1.0
    """
    _validation.integer(k, "k", 1)
    counts = count_ngrams(ids, order, vocab_size)
    levels: list[ModelLevel] = []
    for n in range(1, order + 1):
        table = counts.tables[n - 1]
        d = _katz_discounts(table, k)
        r = table.counts
        ctx, _, per_gram = _context_totals(table, vocab_size)
        types = context_stats(table, vocab_size).types
        values = np.where(r <= k, d[np.minimum(r, k)], 1.0) * r / per_gram
        rows = decode_ngrams(table.keys, n, vocab_size)
        lower = NGramModel("", vocab_size, tuple(levels), True).prob(rows[:, 1:-1], rows[:, -1])
        lower_seen = _per_context(table, vocab_size, lower)
        full = 1 - lower_seen <= 1e-12
        # A context whose every n-gram is seen more than k times keeps no mass for
        # unseen words; give it absolute discounting by 0.5 instead.
        stuck = np.repeat((1 - _per_context(table, vocab_size, values) <= 1e-12) & ~full, types)
        values = np.where(stuck, (r - 0.5) / per_gram, values)
        seen = _per_context(table, vocab_size, values)
        alpha = np.where(full, 0.0, (1 - seen) / np.where(full, 1.0, 1 - lower_seen))
        scale = np.repeat(np.where(full, seen, 1.0), types)
        levels.append(ModelLevel(n, table.keys, values / scale, ctx, alpha))
    return NGramModel("Katz", vocab_size, tuple(levels), True)


def witten_bell(ids: IntArray, vocab_size: int, order: int) -> NGramModel:
    r"""Witten-Bell smoothing: a context's novelty rate decides how far to trust it.

    With :math:`T(h)` the number of distinct words seen after :math:`h`, every
    order is interpolated with the one below:

    .. math::

       P(w \mid h) = \frac{c(hw) + T(h)\,P(w \mid h')}{c(h) + T(h)}.

    Each of the :math:`T(h)` first occurrences was once a new event, so
    :math:`T(h) / (c(h) + T(h))` estimates the chance that the next one is new.
    It is the escape probability of method C in the compressor PPM; see
    :func:`~generativeaikit.ngrams.systems.ppm.ppm_code_lengths`.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The fitted model.

    References
    ----------
    I. H. Witten and T. C. Bell, "The zero-frequency problem: estimating the
    probabilities of novel events in adaptive text compression", *IEEE
    Transactions on Information Theory* 37(4), 1085-1094 (1991).

    Examples
    --------
    >>> model = witten_bell(np.array([0, 1, 0, 1]), 3, 1)
    >>> model.prob(np.zeros((3, 0), dtype=int), np.arange(3)).round(4).tolist()
    [0.4444, 0.4444, 0.1111]
    """
    levels = []
    for table in count_ngrams(ids, order, vocab_size).tables:
        stats = context_stats(table, vocab_size)
        seen = stats.totals + stats.types
        levels.append(
            ModelLevel(
                table.order,
                table.keys,
                table.counts / np.repeat(seen, stats.types),
                stats.keys,
                stats.types / seen,
            )
        )
    return NGramModel("Witten-Bell", vocab_size, tuple(levels))


def absolute_discounting(
    ids: IntArray, vocab_size: int, order: int, discount: float | None = None
) -> NGramModel:
    r"""Absolute discounting: take the same amount :math:`D` from every seen n-gram.

    With :math:`T(h)` the number of distinct words seen after :math:`h`, the
    freed mass goes to the order below:

    .. math::

       P(w \mid h) = \frac{\max(c(hw) - D, 0)}{c(h)}
       + \frac{D\,T(h)}{c(h)}\,P(w \mid h').

    The lower orders use ordinary counts;
    :func:`kneser_ney` with ``modified=False`` is the same model with
    continuation counts there.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.
    discount
        :math:`D` for every order, in ``(0, 1]``. By default each order uses
        :math:`N_1 / (N_1 + 2 N_2)`, the leaving-one-out estimate from its own
        counts of counts (0.5 when nothing was seen once).

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The fitted model.

    Raises
    ------
    ValueError
        ``discount`` is not in ``(0, 1]``.

    References
    ----------
    H. Ney, U. Essen and R. Kneser, "On structuring probabilistic dependences in
    stochastic language modelling", *Computer Speech & Language* 8(1), 1-38
    (1994).

    Examples
    --------
    >>> model = absolute_discounting(np.array([0, 1, 0, 1]), 3, 1, discount=0.5)
    >>> model.prob(np.zeros((3, 0), dtype=int), np.arange(3)).round(4).tolist()
    [0.4583, 0.4583, 0.0833]
    """
    if discount is not None:
        _validation.positive(discount, "discount")
        _validation.probability(discount, "discount")
    levels = []
    for table in count_ngrams(ids, order, vocab_size).tables:
        d = _single_discount(table) if discount is None else discount
        stats = context_stats(table, vocab_size)
        levels.append(
            ModelLevel(
                table.order,
                table.keys,
                (table.counts - d) / np.repeat(stats.totals, stats.types),
                stats.keys,
                d * stats.types / stats.totals,
            )
        )
    return NGramModel("absolute discounting", vocab_size, tuple(levels))


def kneser_ney_discounts(table: NGramTable) -> FloatArray:
    r"""Chen and Goodman's modified Kneser-Ney discounts :math:`(D_1, D_2, D_{3+})`.

    .. math::

       Y = \frac{N_1}{N_1 + 2 N_2}, \quad D_r = r - (r + 1)\, Y \frac{N_{r+1}}{N_r},

    each clipped to :math:`[0, r]`; a missing :math:`N_r` gives :math:`D_r = Y r`.

    Parameters
    ----------
    table
        The counts, or continuation counts, of one order.

    Returns
    -------
    numpy.ndarray
        ``(3,)``, the discounts for counts of 1, 2, and 3 or more.

    Examples
    --------
    >>> from generativeaikit.ngrams import NGramTable
    >>> t = NGramTable(1, np.arange(7), np.array([1, 1, 1, 1, 2, 3, 4]))
    >>> kneser_ney_discounts(t).round(4).tolist()
    [0.6667, 0.0, 0.3333]
    """
    n = table.counts_of_counts(4).astype(np.float64)
    Y = n[1] / (n[1] + 2 * n[2]) if n[1] + 2 * n[2] > 0 else 0.5
    d = np.empty(3)
    for r in (1, 2, 3):
        d[r - 1] = np.clip(r - (r + 1) * Y * n[r + 1] / n[r], 0, r) if n[r] > 0 else Y * r
    return d


def kneser_ney(ids: IntArray, vocab_size: int, order: int, modified: bool = True) -> NGramModel:
    r"""Interpolated Kneser-Ney smoothing (Chen and Goodman's modified form by default).

    .. math::

       P_n(w \mid h) = \frac{\max(c(hw) - D(c(hw)), 0)}{c(h)}
       + \frac{D_1 N_1(h\bullet) + D_2 N_2(h\bullet) + D_{3+} N_{3+}(h\bullet)}{c(h)}
         P_{n-1}(w \mid h'),

    where every order below the highest counts *continuations*,
    :math:`N_{1+}(\bullet\, h w)`, the number of distinct words seen before
    :math:`hw`, instead of occurrences: a word that follows only one context
    ("Francisco" after "San") gets a small unigram probability however
    frequent it is. ``modified=False`` uses one discount
    :math:`D = N_1 / (N_1 + 2 N_2)` per order, as Kneser and Ney did.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.
    modified
        Whether to use three discounts per order instead of one.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The fitted model.

    References
    ----------
    R. Kneser and H. Ney, "Improved backing-off for M-gram language modeling",
    *Proc. ICASSP* 1, 181-184 (1995). S. F. Chen and J. Goodman, "An empirical
    study of smoothing techniques for language modeling", *Proc. ACL*, 310-318
    (1996).

    Examples
    --------
    >>> ids = np.array([0, 1, 0, 1, 0, 2, 1, 1, 2, 0, 3, 1])
    >>> model = kneser_ney(ids, 4, 3)
    >>> h = np.array([[0, 1]] * 4)
    >>> round(float(model.prob(h, np.arange(4)).sum()), 10)
    1.0
    """
    counts = count_ngrams(ids, order, vocab_size)
    levels = []
    for n in range(1, order + 1):
        table = counts.tables[n - 1]
        if n < order:
            table = continuation_table(counts.tables[n], vocab_size)
        d = kneser_ney_discounts(table) if modified else np.full(3, _single_discount(table))
        stats = context_stats(table, vocab_size)
        r = table.counts
        per_gram = np.repeat(stats.totals, stats.types)
        values = np.maximum(r - d[np.minimum(r, 3) - 1], 0) / per_gram
        gamma = (d[0] * stats.n1 + d[1] * stats.n2 + d[2] * stats.n3plus) / stats.totals
        levels.append(ModelLevel(n, table.keys, values, stats.keys, gamma))
    name = "modified Kneser-Ney" if modified else "Kneser-Ney"
    return NGramModel(name, vocab_size, tuple(levels))


def _single_discount(table: NGramTable) -> float:
    """Kneser and Ney's :math:`D = N_1 / (N_1 + 2 N_2)`, or 0.5 with no singletons."""
    n = table.counts_of_counts(2)
    return float(n[1] / (n[1] + 2 * n[2])) if n[1] > 0 else 0.5


def stupid_backoff(ids: IntArray, vocab_size: int, order: int, alpha: float = 0.4) -> NGramModel:
    r"""Brants et al.'s stupid backoff: relative frequencies and a fixed back-off factor.

    .. math::

       S(w \mid h) = \begin{cases} c(hw) / c(h) & c(hw) > 0, \\
       \alpha\, S(w \mid h') & \text{otherwise,} \end{cases}

    down to :math:`\alpha / V` for a word never seen at all. The scores do not
    sum to 1, so their "perplexity" is not a true one; normalize them over the
    vocabulary to compare (see the gallery example).

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.
    alpha
        The factor applied at each step to a shorter history.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramModel
        The model; its scores are not normalized.

    References
    ----------
    T. Brants, A. C. Popat, P. Xu, F. J. Och and J. Dean, "Large language
    models in machine translation", *Proc. EMNLP-CoNLL*, 858-867 (2007).

    Examples
    --------
    >>> model = stupid_backoff(np.array([0, 1, 0, 1]), 3, 2)
    >>> model.prob(np.array([[0], [0]]), np.array([1, 0])).round(4).tolist()
    [1.0, 0.2]
    """
    _validation.probability(alpha, "alpha")
    counts = count_ngrams(ids, order, vocab_size)
    levels = []
    for n in range(1, order + 1):
        table = counts.tables[n - 1]
        ctx, _, per_gram = _context_totals(table, vocab_size)
        levels.append(
            ModelLevel(n, table.keys, table.counts / per_gram, ctx, np.full(ctx.size, alpha), alpha)
        )
    return NGramModel("stupid backoff", vocab_size, tuple(levels), True)


SMOOTHING_METHODS: dict[str, Callable[[IntArray, IntArray, int, int], NGramModel]] = {
    "add-one": lambda train, held, V, n: additive(np.concatenate([train, held]), V, n, 1.0),
    "add-0.01": lambda train, held, V, n: additive(np.concatenate([train, held]), V, n, 0.01),
    "Good-Turing": lambda train, held, V, n: good_turing_model(np.concatenate([train, held]), V, n),
    "Jelinek-Mercer": lambda train, held, V, n: jelinek_mercer(train, held, V, n),
    "Katz": lambda train, held, V, n: katz(np.concatenate([train, held]), V, n),
    "Kneser-Ney": lambda train, held, V, n: kneser_ney(np.concatenate([train, held]), V, n, False),
    "modified Kneser-Ney": lambda train, held, V, n: kneser_ney(
        np.concatenate([train, held]), V, n
    ),
}
"""dict: Name to ``fit(train, heldout, vocab_size, order)``; only Jelinek-Mercer uses heldout."""


def compare_smoothing(
    train: IntArray,
    val: IntArray,
    vocab_size: int,
    order: int = 3,
    fractions: Sequence[float] = (1.0,),
    methods: Sequence[str] | None = None,
    heldout_fraction: float = 0.1,
) -> SmoothingComparison:
    r"""Chen and Goodman's experiment: validation perplexity of each method against training size.

    For each fraction, the first ``fraction`` of ``train`` is used; its last
    ``heldout_fraction`` is held out for Jelinek-Mercer's weights, and the
    other methods count it too. All methods score the same tokens of ``val``
    (from position ``order - 1``).

    Parameters
    ----------
    train
        The training token ids, each in ``[0, vocab_size)``.
    val
        The validation token ids, scored by every method.
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n: it conditions on ``order - 1`` previous tokens.
    fractions
        The training sizes, as fractions of ``train``.
    methods
        The methods to compare, named as in ``SMOOTHING_METHODS``; all of them by
        default.
    heldout_fraction
        The fraction of the training tokens that fits Jelinek-Mercer's weights.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.SmoothingComparison
        The perplexity of each method at each training size.

    References
    ----------
    S. F. Chen and J. Goodman, "An empirical study of smoothing techniques for
    language modeling", *Proc. ACL*, 310-318 (1996).

    Examples
    --------
    >>> ids = np.array([0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 1, 2, 0, 0, 1] * 4)
    >>> cmp = compare_smoothing(ids, ids[:20], 3, 2, methods=["add-one", "Katz"])
    >>> cmp.perplexity.shape
    (2, 1)
    """
    names = tuple(SMOOTHING_METHODS) if methods is None else tuple(methods)
    for name in names:
        if name not in SMOOTHING_METHODS:
            raise ValueError(f"unknown method {name!r}; choose from {sorted(SMOOTHING_METHODS)}")
    _validation.probability(heldout_fraction, "heldout_fraction")
    sizes = []
    pp = np.empty((len(names), len(fractions)))
    for j, frac in enumerate(fractions):
        _validation.probability(frac, "fraction")
        part = train[: int(len(train) * frac)]
        cut = len(part) - int(len(part) * heldout_fraction)
        sizes.append(len(part))
        for i, name in enumerate(names):
            model = SMOOTHING_METHODS[name](part[:cut], part[cut:], vocab_size, order)
            pp[i, j] = perplexity(model, val, start=order - 1)
    return SmoothingComparison(names, np.array(sizes, dtype=np.int64), pp)
