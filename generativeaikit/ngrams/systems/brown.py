r"""Class-based n-gram models (Brown, deSouza, Mercer, Della Pietra and Lai, 1992).

Brown et al. grouped words into classes that keep as much as possible of
the average mutual information between adjacent classes,

.. math::

   I(C_1; C_2) = \sum_{c, c'} p(c, c') \log_2 \frac{p(c, c')}{p_l(c)\, p_r(c')},

by greedy merging, and predicted :math:`P(w \mid v) = P(w \mid c_w) P(c_w \mid c_v)`.
This module uses their windowed version: the ``C`` most frequent words start
as ``C`` classes, each further word enters as a class of its own, and the
pair whose merge loses the least mutual information is merged; at the end the
classes are merged down to one, giving the top of a binary hierarchy.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import BrownClustering, ClassBigramModel, FloatArray, IntArray
from generativeaikit.ngrams.systems.counts import count_ngrams

__all__ = ["average_mutual_information", "brown_clusters", "class_bigram_model", "merge_losses"]


def _terms(p: FloatArray, left: FloatArray, right: FloatArray) -> FloatArray:
    """Elementwise :math:`p \\log_2 (p / (l r))`, 0 where ``p`` is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(p > 0, p * np.log2(p / (left * right)), 0.0))


def average_mutual_information(joint: FloatArray) -> float:
    """The mutual information (bits) of a joint distribution of adjacent classes.

    Parameters
    ----------
    joint
        ``(K, K)`` joint probabilities :math:`P(c, c')` that class :math:`c` is
        followed by class :math:`c'`; they sum to 1.

    Returns
    -------
    float
        The mutual information in bits, 0 when adjacent classes are independent.

    Examples
    --------
    >>> average_mutual_information(np.array([[0.5, 0.0], [0.0, 0.5]]))
    1.0
    """
    P = _validation.array(joint, "joint", ndim=2, finite=True)
    return float(_terms(P, P.sum(1)[:, None], P.sum(0)[None, :]).sum())


def merge_losses(joint: FloatArray) -> FloatArray:
    r"""The mutual information lost by merging each pair of classes, all pairs at once.

    Only terms that involve the two merged classes change, so the loss of
    merging :math:`a` and :math:`b` is their old terms minus the terms of the
    merged class, evaluated for every pair through ``(K, K, K)`` arrays.

    Parameters
    ----------
    joint
        ``(K, K)`` joint probabilities :math:`P(c, c')` that class :math:`c` is
        followed by class :math:`c'`; they sum to 1.

    Returns
    -------
    numpy.ndarray
        ``(K, K)``, symmetric, with ``inf`` on the diagonal.

    Examples
    --------
    >>> merge_losses(np.array([[0.25, 0.25], [0.25, 0.25]])).tolist()
    [[inf, 0.0], [0.0, inf]]
    """
    P = _validation.array(joint, "joint", ndim=2, finite=True)
    K = len(P)
    pl, pr = P.sum(1), P.sum(0)
    q = _terms(P, pl[:, None], pr[None, :])
    involved = q.sum(1) + q.sum(0) - np.diag(q)
    before = involved[:, None] + involved[None, :] - q - q.T
    lab = pl[:, None] + pl[None, :]
    rab = pr[:, None] + pr[None, :]
    rows = P[:, None, :] + P[None, :, :]  # rows[a, b, c] = P[a, c] + P[b, c]
    cols = P.T[:, None, :] + P.T[None, :, :]  # cols[a, b, c] = P[c, a] + P[c, b]
    row_terms = _terms(rows, lab[:, :, None], pr[None, None, :]).sum(2)
    col_terms = _terms(cols, pl[None, None, :], rab[:, :, None]).sum(2)
    diag = np.diag(P)
    # Remove c in {a, b}: those cells belong to the merged class's own entry.
    row_terms -= _terms(diag[:, None] + P.T, lab, pr[:, None])  # c = a: P[a, a] + P[b, a]
    row_terms -= _terms(P + diag[None, :], lab, pr[None, :])  # c = b: P[a, b] + P[b, b]
    col_terms -= _terms(diag[:, None] + P, pl[:, None], rab)  # c = a: P[a, a] + P[a, b]
    col_terms -= _terms(P.T + diag[None, :], pl[None, :], rab)  # c = b: P[b, a] + P[b, b]
    merged = _terms(diag[:, None] + P + P.T + diag[None, :], lab, rab)
    loss = before - (row_terms + col_terms + merged)
    loss[np.arange(K), np.arange(K)] = np.inf
    return np.asarray(loss)


def brown_clusters(
    ids: IntArray, vocab_size: int, n_clusters: int, n_words: int | None = None
) -> BrownClustering:
    """Cluster the ``n_words`` most frequent words into ``n_clusters`` classes.

    Parameters
    ----------
    ids
        Token ids in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size.
    n_clusters
        The number of classes ``C``.
    n_words
        How many words to cluster, most frequent first (default all seen
        words); the rest get class -1. The cost is about
        ``n_words * C**3``.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.BrownClustering
        The class of every word and the record of the merges.

    References
    ----------
    P. F. Brown, V. J. Della Pietra, P. V. deSouza, J. C. Lai and R. L.
    Mercer, "Class-based n-gram models of natural language", *Computational
    Linguistics* 18(4), 467-479 (1992).

    Examples
    --------
    Words 0 and 1 are interchangeable, and so are 2 and 3:

    >>> ids = np.array([0, 2, 1, 3, 0, 3, 1, 2] * 4)
    >>> brown_clusters(ids, 4, 2).clusters.tolist()
    [0, 0, 1, 1]
    """
    _validation.integer(vocab_size, "vocab_size", 1)
    _validation.integer(n_clusters, "n_clusters", 1)
    table = count_ngrams(ids, 2, vocab_size).tables[1]
    freq = np.bincount(np.asarray(ids, dtype=np.int64), minlength=vocab_size)
    seen = int((freq > 0).sum())
    total = seen if n_words is None else n_words
    _validation.integer(total, "n_words", n_clusters)
    if total > seen:
        raise ValueError(f"n_words must be at most the {seen} words seen")
    order = np.argsort(-freq, kind="stable")[:total]
    x, y = table.keys // vocab_size, table.keys % vocab_size
    slot = np.full(vocab_size, -1, dtype=np.int64)
    slot[order[:n_clusters]] = np.arange(n_clusters)

    def joint(K: int) -> FloatArray:
        sx = np.where(slot[x] >= 0, slot[x], K)
        sy = np.where(slot[y] >= 0, slot[y], K)
        c = np.bincount(sx * (K + 1) + sy, weights=table.counts, minlength=(K + 1) ** 2)
        P = c.reshape(K + 1, K + 1)[:K, :K]
        return np.asarray(P / max(P.sum(), 1.0))

    def merge(K: int) -> tuple[int, int, float]:
        P = joint(K)
        loss = merge_losses(P)
        i, j = (int(v) for v in np.unravel_index(np.argmin(loss), loss.shape))
        a, b = min(i, j), max(i, j)
        slot[slot == b] = a
        slot[slot == K - 1] = b  # keep slots compact: the last one moves into b
        return a, b, average_mutual_information(P) - float(loss[a, b])

    mi = []
    for w in order[n_clusters:]:
        slot[w] = n_clusters
        mi.append(merge(n_clusters + 1)[2])
    clusters = slot.copy()
    names = list(range(n_clusters))
    merges = []
    for K in range(n_clusters, 1, -1):
        a, b, _ = merge(K)
        merges.append((names[a], names[b]))
        names[b] = names[K - 1]
        names.pop()
    return BrownClustering(
        clusters, n_clusters, np.array(merges, dtype=np.int64).reshape(-1, 2), np.array(mi)
    )


def class_bigram_model(
    ids: IntArray, clustering: BrownClustering, alpha: float = 0.1
) -> ClassBigramModel:
    r"""Estimate :math:`P(w \mid c_w)` and add-``alpha`` :math:`P(c' \mid c)` from ``ids``.

    Words with class -1 share one extra class.

    Parameters
    ----------
    ids
        The training token ids, as given to :func:`brown_clusters`.
    clustering
        The word classes, from :func:`brown_clusters`.
    alpha
        The count added to every class pair before normalizing.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.ClassBigramModel
        The fitted model.

    Examples
    --------
    >>> ids = np.array([0, 2, 1, 3, 0, 3, 1, 2] * 4)
    >>> model = class_bigram_model(ids, brown_clusters(ids, 4, 2))
    >>> model.prob(np.array([[0], [0]]), np.array([2, 1])).round(3).tolist()
    [0.494, 0.003]
    """
    _validation.positive(alpha, "alpha")
    c = np.where(clustering.clusters >= 0, clustering.clusters, clustering.n_clusters)
    K = clustering.n_clusters + 1
    arr = np.asarray(ids, dtype=np.int64)
    freq = np.bincount(arr, minlength=len(c)).astype(np.float64)
    class_freq = np.bincount(c, weights=freq, minlength=K)
    emission = freq / np.maximum(class_freq[c], 1.0)
    trans = np.bincount(c[arr[:-1]] * K + c[arr[1:]], minlength=K * K).reshape(K, K) + alpha
    return ClassBigramModel(c, emission, trans / trans.sum(axis=1, keepdims=True))
