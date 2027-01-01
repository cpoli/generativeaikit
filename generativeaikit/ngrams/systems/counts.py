"""Counting n-grams with NumPy: integer codes, sorted tables and binary-search lookup.

Every count-based model in :mod:`generativeaikit.ngrams` is built from these pieces. An
n-gram :math:`w_1 \\dots w_n` over a vocabulary of size :math:`V` is stored as
the integer :math:`\\sum_i w_i V^{n-i}`, so a table of distinct n-grams is a
sorted ``int64`` array and a lookup is :func:`numpy.searchsorted`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import ContextStats, IntArray, NGramCounts, NGramTable

__all__ = [
    "context_lookup",
    "context_stats",
    "continuation_table",
    "count_ngrams",
    "encode_ngrams",
    "lookup",
    "windows",
]


_MAX_CODE = 2**62


def _check_ids(ids: object, vocab_size: int) -> IntArray:
    arr = _validation.array(ids, "ids", ndim=1, kind="iu")
    if arr.size and (arr.min() < 0 or arr.max() >= vocab_size):
        raise ValueError(f"ids must lie in [0, {vocab_size})")
    return arr.astype(np.int64, copy=False)


def _check_order(order: int, vocab_size: int) -> None:
    _validation.integer(order, "order", 1)
    _validation.integer(vocab_size, "vocab_size", 1)
    if vocab_size**order >= _MAX_CODE:
        raise ValueError("vocab_size**order must be below 2**62 to fit int64 codes")


def windows(ids: IntArray, n: int) -> IntArray:
    """All length-``n`` windows of ``ids`` as rows of an ``(len(ids) - n + 1, n)`` array.

    Parameters
    ----------
    ids
        The token stream, shape ``(N,)``.
    n
        The window length; 0 gives ``N + 1`` empty rows.

    Returns
    -------
    numpy.ndarray
        ``(N - n + 1, n)``; row ``i`` is ``ids[i : i + n]``.

    Examples
    --------
    >>> windows(np.array([1, 2, 3, 4]), 2).tolist()
    [[1, 2], [2, 3], [3, 4]]
    """
    if n == 0:
        return np.zeros((len(ids) + 1, 0), dtype=np.int64)
    if len(ids) < n:
        return np.zeros((0, n), dtype=np.int64)
    return sliding_window_view(ids, n)


def encode_ngrams(rows: IntArray, vocab_size: int) -> IntArray:
    """Encode each row :math:`w_1 \\dots w_n` as :math:`\\sum_i w_i V^{n-i}`.

    Parameters
    ----------
    rows
        The n-grams, one per row, shape ``(m, n)``, ids in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size :math:`V`, the base of the code.

    Returns
    -------
    numpy.ndarray
        One integer code per row, shape ``(m,)``; codes sort in the same order
        as the n-grams.

    Examples
    --------
    >>> encode_ngrams(np.array([[1, 2], [0, 3]]), 10).tolist()
    [12, 3]
    """
    n = rows.shape[1]
    powers = vocab_size ** np.arange(n - 1, -1, -1, dtype=np.int64)
    return np.asarray(np.asarray(rows, dtype=np.int64) @ powers, dtype=np.int64)


def count_ngrams(ids: IntArray, order: int, vocab_size: int) -> NGramCounts:
    """Count every n-gram of orders 1 to ``order`` in a token stream.

    Parameters
    ----------
    ids
        Token ids in ``[0, vocab_size)``.
    order
        The highest n.
    vocab_size
        The vocabulary size :math:`V`; ``V**order`` must be below :math:`2^{62}`.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramCounts
        One sorted table per order.

    Examples
    --------
    >>> counts = count_ngrams(np.array([0, 1, 0, 1, 1]), 2, 2)
    >>> counts.tables[1].keys.tolist(), counts.tables[1].counts.tolist()
    ([1, 2, 3], [2, 1, 1])
    """
    _check_order(order, vocab_size)
    arr = _check_ids(ids, vocab_size)
    tables = []
    for n in range(1, order + 1):
        keys, counts = np.unique(encode_ngrams(windows(arr, n), vocab_size), return_counts=True)
        tables.append(NGramTable(n, keys.astype(np.int64), counts.astype(np.int64)))
    return NGramCounts(vocab_size, tuple(tables))


def lookup(table: NGramTable, keys: IntArray) -> IntArray:
    """Return the count of each key in ``table``, 0 for keys it does not hold.

    Parameters
    ----------
    table
        The counts, from :func:`count_ngrams`.
    keys
        Codes from :func:`encode_ngrams` for n-grams of the table's order.

    Returns
    -------
    numpy.ndarray
        One count per key, the same shape as ``keys``.

    Examples
    --------
    >>> table = count_ngrams(np.array([0, 1, 1]), 1, 2).tables[0]
    >>> lookup(table, np.array([1, 0, 1])).tolist()
    [2, 1, 2]
    """
    return _lookup(table.keys, table.counts, keys)


def _lookup(keys: IntArray, values: npt.NDArray[np.generic], query: IntArray) -> IntArray:
    if keys.size == 0:
        return np.zeros(query.shape, dtype=values.dtype)
    idx = np.minimum(np.searchsorted(keys, query), keys.size - 1)
    out: IntArray = np.where(keys[idx] == query, values[idx], 0)
    return out


def context_stats(table: NGramTable, vocab_size: int) -> ContextStats:
    """Group an order-n table by its (n - 1)-token context.

    Returns, for every context :math:`h` that occurs, the total count
    :math:`c(h) = \\sum_w c(hw)`, the number of distinct continuations
    :math:`N_{1+}(h\\,\\bullet)`, and how many continuations were seen exactly
    once, twice, and three or more times (the statistics of Kneser-Ney and
    Katz smoothing). For order 1 there is one context, the empty one, with code 0.

    Parameters
    ----------
    table
        The order-n counts, from :func:`count_ngrams`.
    vocab_size
        Vocabulary size ``V``.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.ContextStats
        One row of statistics per context, sorted by context code.

    Examples
    --------
    >>> table = count_ngrams(np.array([0, 1, 0, 1, 1]), 2, 2).tables[1]
    >>> stats = context_stats(table, 2)
    >>> stats.keys.tolist(), stats.totals.tolist(), stats.types.tolist()
    ([0, 1], [2, 2], [1, 2])
    """
    ctx = table.keys // vocab_size
    keys, start = np.unique(ctx, return_index=True)
    c = table.counts

    def per_context(values: IntArray) -> IntArray:
        if keys.size == 0:
            return np.zeros(0, dtype=np.int64)
        return np.asarray(np.add.reduceat(values, start), dtype=np.int64)

    ones = np.ones_like(c)
    return ContextStats(
        keys=keys.astype(np.int64),
        totals=per_context(c),
        types=per_context(ones),
        n1=per_context((c == 1).astype(np.int64)),
        n2=per_context((c == 2).astype(np.int64)),
        n3plus=per_context((c >= 3).astype(np.int64)),
    )


def continuation_table(table: NGramTable, vocab_size: int) -> NGramTable:
    """Kneser-Ney continuation counts of order ``n - 1`` from an order-``n`` table.

    The count of :math:`w_2 \\dots w_n` becomes :math:`N_{1+}(\\bullet\\, w_2 \\dots w_n)`,
    the number of distinct words seen before it.

    Parameters
    ----------
    table
        The order-n counts, from :func:`count_ngrams`.
    vocab_size
        Vocabulary size ``V``.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NGramTable
        The continuation counts, a table of order ``n - 1``.

    Examples
    --------
    >>> table = count_ngrams(np.array([0, 1, 0, 1, 1]), 2, 2).tables[1]
    >>> cont = continuation_table(table, 2)
    >>> cont.keys.tolist(), cont.counts.tolist()
    ([0, 1], [1, 2])
    """
    if table.order < 2:
        raise ValueError("continuation counts need a table of order 2 or more")
    suffix = table.keys % vocab_size ** (table.order - 1)
    keys, counts = np.unique(suffix, return_counts=True)
    return NGramTable(table.order - 1, keys.astype(np.int64), counts.astype(np.int64))


def context_lookup(stats: ContextStats, keys: IntArray) -> tuple[IntArray, ...]:
    """Look up (totals, types, n1, n2, n3plus) for each context code, zeros when unseen.

    Parameters
    ----------
    stats
        The statistics of every seen context, from :func:`context_stats`.
    keys
        Context codes, from :func:`encode_ngrams`.

    Returns
    -------
    tuple of numpy.ndarray
        Five arrays shaped like ``keys``: the total count, the number of distinct
        continuations, and how many of those were seen once, twice, and three or
        more times.
    """
    return tuple(
        _lookup(stats.keys, values, keys)
        for values in (stats.totals, stats.types, stats.n1, stats.n2, stats.n3plus)
    )
