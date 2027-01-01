r"""Suffix arrays (Manber and Myers, 1990) and unbounded-n counts (infini-gram, 2024).

A suffix array lists the start of every suffix of a corpus in sorted order,
so all occurrences of any pattern form one contiguous block, found by binary
search in :math:`O(L \log N)`. Prefix doubling sorts suffixes by their first
:math:`2^k` tokens in :math:`\log N` rounds. infini-gram uses the array to
count n-grams of any length, and backs off from the *whole* history to the
longest suffix that occurs in the corpus:

.. math::

   P_\infty(w \mid h) = \frac{c(h' w)}{c(h')}, \qquad
   h' = \text{the longest suffix of } h \text{ with } c(h') > 0.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import InfiniGramResult, IntArray, SuffixArray

__all__ = ["build_suffix_array", "count_occurrences", "infinigram", "lcp_array", "suffix_range"]


def build_suffix_array(tokens: IntArray) -> SuffixArray:
    r"""Sort all suffixes by prefix doubling.

    Round ``k`` sorts suffixes by the pair (rank of the first :math:`2^k`
    tokens, rank of the next :math:`2^k`), so ranks of :math:`2^{k+1}`-token
    prefixes follow; it stops when every rank is distinct. Each round is one
    ``np.lexsort``, :math:`O(N \log N)`, for :math:`O(N \log^2 N)` in all.

    Parameters
    ----------
    tokens
        The corpus as token ids, shape ``(N,)``.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.SuffixArray
        The corpus with the start positions of its suffixes in sorted order.

    References
    ----------
    U. Manber and G. Myers, "Suffix arrays: a new method for on-line string
    searches", *Proc. 1st ACM-SIAM SODA*, 319-327 (1990); *SIAM J. Comput.*
    22(5), 935-948 (1993), doi:10.1137/0222058.

    Examples
    --------
    >>> build_suffix_array(np.array([1, 0, 1, 0, 2])).positions.tolist()
    [1, 3, 0, 2, 4]
    """
    t = _validation.array(tokens, "tokens", ndim=1, kind="iu").astype(np.int64)
    n = len(t)
    rank = np.unique(t, return_inverse=True)[1].reshape(-1).astype(np.int64)
    order = np.argsort(rank, kind="stable")
    k = 1
    while n and np.max(rank) < n - 1:
        second = np.full(n, -1, dtype=np.int64)
        second[: n - k] = rank[k:] if k < n else second[:0]
        order = np.lexsort((second, rank))
        changed = np.ones(n, dtype=np.int64)
        changed[1:] = (rank[order][1:] != rank[order][:-1]) | (
            second[order][1:] != second[order][:-1]
        )
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.cumsum(changed) - 1
        k *= 2
    return SuffixArray(t, order.astype(np.int64))


def _compare(
    index: SuffixArray, starts: IntArray, patterns: IntArray, lengths: IntArray
) -> IntArray:
    """Sign of (suffix at ``starts`` truncated to ``lengths``) minus each pattern."""
    t = index.tokens
    L = patterns.shape[1]
    at = starts[:, None] + np.arange(L)
    s = np.where(at < len(t), t[np.minimum(at, max(len(t) - 1, 0))] if len(t) else -1, -1)
    diff = (s != patterns) & (np.arange(L) < lengths[:, None])
    first = diff.argmax(axis=1)
    rows = np.arange(len(starts))
    out: IntArray = np.where(diff.any(axis=1), np.sign(s[rows, first] - patterns[rows, first]), 0)
    return out


def suffix_range(
    index: SuffixArray, patterns: IntArray, lengths: IntArray | None = None
) -> tuple[IntArray, IntArray]:
    """Binary-search the block of suffixes that start with each pattern.

    Parameters
    ----------
    index
        From :func:`build_suffix_array`.
    patterns
        ``(m, L)`` token ids, all searched at once.
    lengths
        Use only the first ``lengths[i]`` tokens of pattern ``i`` (default
        ``L``); length 0 matches every suffix.

    Returns
    -------
    tuple of numpy.ndarray
        ``(lo, hi)``: suffixes ``index.positions[lo[i]:hi[i]]`` start with pattern ``i``.

    Examples
    --------
    >>> sa = build_suffix_array(np.array([1, 0, 1, 0, 2]))
    >>> lo, hi = suffix_range(sa, np.array([[1, 0], [0, 2], [2, 2]]))
    >>> lo.tolist(), hi.tolist()
    ([2, 1, 5], [4, 2, 5])
    """
    P = _validation.array(patterns, "patterns", ndim=2, kind="iu").astype(np.int64)
    m, L = P.shape
    lens = np.full(m, L, dtype=np.int64) if lengths is None else np.asarray(lengths, np.int64)
    if lens.shape != (m,) or (lens < 0).any() or (lens > L).any():
        raise ValueError("lengths must hold one value in [0, L] per pattern")
    n = len(index.positions)
    bounds = []
    for upper in (False, True):
        lo, hi = np.zeros(m, dtype=np.int64), np.full(m, n, dtype=np.int64)
        while (active := lo < hi).any():
            mid = (lo + hi) // 2
            sign = np.zeros(m, dtype=np.int64)
            sign[active] = _compare(index, index.positions[mid[active]], P[active], lens[active])
            right = active & ((sign <= 0) if upper else (sign < 0))
            lo = np.where(right, mid + 1, lo)
            hi = np.where(active & ~right, mid, hi)
        bounds.append(lo)
    return bounds[0], bounds[1]


def count_occurrences(index: SuffixArray, patterns: IntArray) -> IntArray:
    """How often each row of ``patterns`` occurs in the corpus, at any length.

    Parameters
    ----------
    index
        The corpus and its sorted suffixes, from :func:`build_suffix_array`.
    patterns
        The n-grams to count, one per row, shape ``(m, n)`` for any ``n``.

    Returns
    -------
    numpy.ndarray
        One count per pattern, shape ``(m,)``; 0 for a pattern never seen.

    Examples
    --------
    >>> sa = build_suffix_array(np.array([1, 0, 1, 0, 2]))
    >>> count_occurrences(sa, np.array([[1, 0], [0, 1], [2, 0]])).tolist()
    [2, 1, 0]
    """
    lo, hi = suffix_range(index, patterns)
    return np.asarray(hi - lo, dtype=np.int64)


def lcp_array(index: SuffixArray) -> IntArray:
    """Kasai's longest-common-prefix array: ``lcp[i]`` for suffixes ``i - 1`` and ``i``.

    ``lcp[0] = 0``. The largest entry is the length of the longest repeated
    substring.

    Parameters
    ----------
    index
        The corpus and its sorted suffixes, from :func:`build_suffix_array`.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` prefix lengths in tokens, in suffix-array order.

    References
    ----------
    T. Kasai, G. Lee, H. Arimura, S. Arikawa and K. Park, "Linear-time
    longest-common-prefix computation in suffix arrays and its applications",
    *CPM 2001*, LNCS 2089, 181-192, doi:10.1007/3-540-48194-X_17.

    Examples
    --------
    >>> lcp_array(build_suffix_array(np.array([1, 0, 1, 0, 2]))).tolist()
    [0, 1, 0, 2, 0]
    """
    t, sa = index.tokens, index.positions
    n = len(t)
    rank = np.empty(n, dtype=np.int64)
    rank[sa] = np.arange(n)
    lcp = np.zeros(n, dtype=np.int64)
    h = 0
    for i in range(n):  # Kasai: h drops by at most 1 from one text position to the next
        if rank[i] == 0:
            h = 0
            continue
        j = int(sa[rank[i] - 1])
        while i + h < n and j + h < n and t[i + h] == t[j + h]:
            h += 1
        lcp[rank[i]] = h
        h = max(h - 1, 0)
    return lcp


def infinigram(index: SuffixArray, ids: IntArray, start: int = 1) -> InfiniGramResult:
    r"""Score each token of ``ids`` from the longest suffix of its history seen in the corpus.

    For position ``t`` the history is all of ``ids[:t]``. The suffix length
    grows one token at a time (all positions at once) until no position's
    suffix occurs followed by a token; there is no upper limit on ``n``.

    Parameters
    ----------
    index
        The corpus, from :func:`build_suffix_array`.
    ids
        The test stream.
    start
        The first scored position.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.InfiniGramResult
        One entry per scored position ``start, ..., len(ids) - 1``.

    References
    ----------
    J. Liu, S. Min, L. Zettlemoyer, Y. Choi and H. Hajishirzi, "Infini-gram:
    scaling unbounded n-gram language models to a trillion tokens", *COLM*
    (2024), arXiv:2401.17377.

    Examples
    --------
    >>> sa = build_suffix_array(np.array([0, 1, 2, 3, 1, 2, 4, 1, 2, 3]))
    >>> r = infinigram(sa, np.array([0, 1, 2, 3]))
    >>> r.effective_n.tolist(), r.prob.round(3).tolist(), r.prediction.tolist()
    ([2, 3, 4], [1.0, 1.0, 1.0], [1, 2, 3])
    """
    q = _validation.array(ids, "ids", ndim=1, kind="iu").astype(np.int64)
    _validation.integer(start, "start", 0)
    if start >= len(q):
        raise ValueError("start must leave at least one token to score")
    t = index.tokens
    N = len(t)
    if N == 0:
        raise ValueError("the corpus is empty")
    targets = np.arange(start, len(q))
    m = len(targets)
    best = np.zeros(m, dtype=np.int64)  # longest usable suffix length so far
    lo, hi = np.zeros(m, dtype=np.int64), np.full(m, N, dtype=np.int64)
    active = np.ones(m, dtype=bool) & (targets > 0)
    L = 0
    while active.any():
        L += 1
        active &= targets >= L
        pos = targets[active]
        pats = q[pos[:, None] - L + np.arange(L)]
        a, b = suffix_range(index, pats)
        ends = (N >= L) & (t[N - L :] == pats).all(axis=1)  # the corpus's last suffix has no next
        found = (b - a - ends) > 0
        idx = np.flatnonzero(active)[found]
        best[idx], lo[idx], hi[idx] = L, a[found], b[found]
        active[np.flatnonzero(active)[~found]] = False
    counts = np.zeros(m, dtype=np.int64)
    prob = np.zeros(m)
    prediction = np.zeros(m, dtype=np.int64)
    for i in range(m):
        after = index.positions[lo[i] : hi[i]] + best[i]
        nxt = t[after[after < N]]
        freq = np.bincount(nxt)
        counts[i] = len(nxt)
        prob[i] = (freq[q[targets[i]]] if q[targets[i]] < len(freq) else 0) / len(nxt)
        prediction[i] = np.argmax(freq)
    return InfiniGramResult(best + 1, prob, counts, prediction)
