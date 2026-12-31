r"""Relevance feedback: moving a query towards documents known, or imagined, to be relevant.

Rocchio's rule moves the query vector towards the mean of the relevant documents and away
from the mean of the others,

.. math::

   \vec q' = \alpha\, \vec q
     + \frac{\beta}{|R|} \sum_{\vec d \in R} \vec d
     - \frac{\gamma}{|N|} \sum_{\vec d \in N} \vec d ,

so the query picks up the words that the documents use and the user did not. HyDE applies
the same average to documents that a language model *writes* as an answer to the query: they
may be wrong in detail, but they are in the vocabulary of the documents.

The language model here is a stand-in, :func:`hypothetical_documents`, which writes on the
right topic with a given probability.

References
----------
J. J. Rocchio, "Relevance feedback in information retrieval", in G. Salton (ed.), *The SMART
Retrieval System: Experiments in Automatic Document Processing*, Prentice-Hall, 313-323,
1971; L. Gao, X. Ma, J. Lin and J. Callan, "Precise zero-shot dense retrieval without
relevance labels", *ACL*, 1762-1777, 2023.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.tools.core.base import BoolArray, FeedbackTask, FloatArray
from generativeaikit.tools.utils import as_rng

__all__ = [
    "hyde",
    "hypothetical_documents",
    "precision_at_k",
    "rocchio",
    "vocabulary_gap_task",
]

_LENGTH = 20  # words per document


def _tfidf(counts: FloatArray, idf: FloatArray) -> FloatArray:
    x = counts * idf
    out: FloatArray = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    return out


def vocabulary_gap_task(
    n_topics: int = 20,
    docs_per_topic: int = 30,
    n_queries: int = 200,
    gap: float = 0.9,
    seed: int | np.random.Generator = 0,
) -> FeedbackTask:
    """Documents and queries about the same topics in partly different words.

    Each topic has 10 words that its documents use and 3 that users prefer. A document has
    20 words: half are common to all topics, and each of the others is a document word with
    probability ``gap`` and a user word otherwise. A query is 2 user words and 2 common words.

    Parameters
    ----------
    n_topics : int, default 20
        Number of topics, at least 2.
    docs_per_topic : int, default 30
        Documents on each topic, at least 1.
    n_queries : int, default 200
        Number of queries, at least 1.
    gap : float, default 0.9
        Probability that a topical word of a document is one that users do not type; at 1,
        a query shares only common words with the documents it needs.
    seed : int or numpy.random.Generator, default 0
        Seed of the texts.

    Returns
    -------
    FeedbackTask
        Unit-length tf-idf vectors with their topics.

    Examples
    --------
    >>> t = vocabulary_gap_task(5, 10, 8)
    >>> t.documents.shape, t.queries.shape, int(t.relevant().sum())
    ((50, 115), (8, 115), 80)
    """
    _validation.integer(n_topics, "n_topics", minimum=2)
    _validation.integer(docs_per_topic, "docs_per_topic", minimum=1)
    _validation.integer(n_queries, "n_queries", minimum=1)
    _validation.probability(gap, "gap")
    rng = as_rng(seed)
    common = 50
    vocab = common + 13 * n_topics
    probs = np.zeros((n_topics, vocab))
    probs[:, :common] = 0.5 / common
    for t in range(n_topics):
        start = common + 13 * t
        probs[t, start : start + 10] = 0.5 * gap / 10
        probs[t, start + 10 : start + 13] = 0.5 * (1 - gap) / 3
    topics = np.repeat(np.arange(n_topics), docs_per_topic)
    counts = rng.multinomial(_LENGTH, probs[topics]).astype(np.float64)
    idf = np.log((1 + len(counts)) / (1 + (counts > 0).sum(axis=0))) + 1
    query_topics = rng.integers(0, n_topics, n_queries)
    q = np.zeros((n_queries, vocab))
    for i, t in enumerate(query_topics.tolist()):
        q[i, common + 13 * t + 10 + rng.choice(3, 2, replace=False)] = 1
        q[i, rng.choice(common, 2, replace=False)] = 1
    return FeedbackTask(_tfidf(counts, idf), topics, _tfidf(q, idf), query_topics, probs, idf)


def rocchio(
    query: npt.ArrayLike,
    relevant: npt.ArrayLike,
    nonrelevant: npt.ArrayLike | None = None,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.15,
) -> FloatArray:
    """Rocchio's updated query vector.

    Negative weights are set to 0, as is usual for word vectors.

    Parameters
    ----------
    query : array_like
        The query vector, shape ``(V,)``.
    relevant : array_like
        Vectors of the documents judged relevant, shape ``(R, V)``; ``R`` may be 0.
    nonrelevant : array_like, optional
        Vectors of the documents judged not relevant, shape ``(N, V)``. Default: none.
    alpha : float, default 1.0
        Weight of the original query.
    beta : float, default 0.75
        Weight of the mean relevant document.
    gamma : float, default 0.15
        Weight of the mean non-relevant document.

    Returns
    -------
    numpy.ndarray
        The new query, shape ``(V,)``.

    Examples
    --------
    >>> rocchio([1, 0, 0], [[0, 1, 0], [1, 1, 0]], [[0, 0, 1]]).tolist()
    [1.375, 0.75, 0.0]
    """
    q = np.asarray(query, dtype=np.float64)
    out = alpha * q
    for docs, weight in ((relevant, beta), (nonrelevant, -gamma)):
        d = np.zeros((0, q.size)) if docs is None else np.asarray(docs, dtype=np.float64)
        d = d.reshape(-1, q.size)
        if len(d):
            out = out + weight * d.mean(axis=0)
    result: FloatArray = np.maximum(out, 0)
    return result


def hypothetical_documents(
    task: FeedbackTask, n: int = 4, p_know: float = 0.9, seed: int | np.random.Generator = 0
) -> FloatArray:
    """Documents that a scripted language model writes in answer to each query.

    For each query the writer knows the topic with probability ``p_know``; otherwise it
    writes all ``n`` documents about a random topic. The documents are new draws, not
    copies of any in the collection.

    Parameters
    ----------
    task : FeedbackTask
        The queries, and the word distribution of each topic.
    n : int, default 4
        Documents written per query, at least 1.
    p_know : float, default 0.9
        Probability that the writer knows what the query is about.
    seed : int or numpy.random.Generator, default 0
        Seed of the texts.

    Returns
    -------
    numpy.ndarray
        Unit-length tf-idf vectors, shape ``(Q, n, V)``.

    Examples
    --------
    >>> hypothetical_documents(vocabulary_gap_task(5, 10, 8), n=2).shape
    (8, 2, 115)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.probability(p_know, "p_know")
    rng = as_rng(seed)
    q = len(task.query_topics)
    guess = rng.integers(0, len(task.word_probs), q)
    topic = np.where(rng.random(q) < p_know, task.query_topics, guess)
    counts = rng.multinomial(_LENGTH, task.word_probs[topic][:, None], size=(q, n))
    return _tfidf(counts.astype(np.float64), task.idf)


def hyde(query: npt.ArrayLike, generated: npt.ArrayLike) -> FloatArray:
    r"""The HyDE query: the mean of the query and the generated documents.

    It is :func:`rocchio` with ``alpha`` :math:`= 1/(n+1)`, ``beta`` :math:`= n/(n+1)` and no
    non-relevant documents.

    Parameters
    ----------
    query : array_like
        The query vector, shape ``(V,)``.
    generated : array_like
        Vectors of the ``n`` generated documents, shape ``(n, V)``.

    Returns
    -------
    numpy.ndarray
        The new query, shape ``(V,)``.

    Examples
    --------
    >>> hyde([1, 0], [[0, 1], [0, 1], [0, 1]]).tolist()
    [0.25, 0.75]
    """
    n = len(np.asarray(generated))
    return rocchio(query, generated, alpha=1 / (n + 1), beta=n / (n + 1), gamma=0)


def precision_at_k(
    scores: npt.ArrayLike, relevant: npt.ArrayLike, k: int = 10, seen: npt.ArrayLike | None = None
) -> FloatArray:
    """Fraction of relevant documents among the top ``k`` of each query.

    Parameters
    ----------
    scores : array_like
        Scores of shape ``(Q, D)``, larger is better; ties go to the lower index.
    relevant : array_like
        Boolean matrix of shape ``(Q, D)``.
    k : int, default 10
        Cut-off, at least 1.
    seen : array_like, optional
        Boolean matrix of shape ``(Q, D)`` of documents to leave out of the ranking, such as
        those the user has already judged. Default: none.

    Returns
    -------
    numpy.ndarray
        One precision per query, shape ``(Q,)``.

    Examples
    --------
    >>> precision_at_k([[3, 2, 1]], [[True, False, True]], k=2).tolist()
    [0.5]
    >>> precision_at_k([[3, 2, 1]], [[True, False, True]], k=1, seen=[[True, True, False]]).tolist()
    [1.0]
    """
    _validation.integer(k, "k", minimum=1)
    s = np.array(scores, dtype=np.float64)
    rel: BoolArray = np.asarray(relevant, dtype=np.bool_)
    if seen is not None:
        mask = np.asarray(seen, dtype=np.bool_)
        s[mask] = -np.inf
        rel = rel & ~mask
    order = np.argsort(-s, axis=1, kind="stable")[:, :k]
    out: FloatArray = np.take_along_axis(rel, order, axis=1).mean(axis=1)
    return out
