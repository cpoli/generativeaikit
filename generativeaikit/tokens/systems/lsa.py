"""Latent semantic analysis (Deerwester et al., 1990): a truncated SVD of word-document counts.

Count each word in each document, weight the counts, and keep the top
:math:`k` singular directions of the term-document matrix
:math:`X \\approx U_k \\Sigma_k V_k^\\top`. Rows of :math:`U_k\\Sigma_k` are
dense word vectors; words that never share a document can still be close
when they share neighbours. By Eckart and Young (1936) the truncation is the
best rank-:math:`k` approximation in the Frobenius norm,

.. math::

   \\min_{\\operatorname{rank} A \\le k} \\lVert X - A \\rVert_F^2
   = \\sum_{i > k} \\sigma_i^2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.tokens.core.base import Embeddings, Vocab

__all__ = ["log_entropy", "lsa", "rank_k", "term_document"]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = np.ndarray


def term_document(documents: Sequence[Sequence[str]], vocab: Vocab) -> FloatArray:
    """Count each vocabulary word in each document; unknown words are dropped.

    The matrix has shape ``(len(vocab), len(documents))``.

    Parameters
    ----------
    documents
        The documents, each a sequence of words.
    vocab
        The words to count, one row each.

    Returns
    -------
    numpy.ndarray
        ``X[i, j]`` is how often word ``i`` occurs in document ``j``.

    Examples
    --------
    >>> from generativeaikit.tokens import build_vocab
    >>> term_document([["a", "b", "a"], ["b"]], build_vocab(["a", "b"])).tolist()
    [[2.0, 0.0], [1.0, 1.0]]
    """
    X = np.zeros((len(vocab), len(documents)))
    for j, doc in enumerate(documents):
        np.add.at(X[:, j], vocab.encode(doc), 1.0)
    return X


def log_entropy(X: FloatArray) -> FloatArray:
    """Log-entropy weighting: ``log(1 + x)`` times one minus the word's normalised entropy.

    A word spread evenly over all documents gets weight 0; a word confined to
    one document keeps weight 1 (Dumais, 1991).

    Parameters
    ----------
    X
        Term-document counts, one row per word, as from :func:`term_document`.

    Returns
    -------
    numpy.ndarray
        The weighted matrix, same shape as ``X``.

    Examples
    --------
    >>> W = log_entropy(np.array([[1.0, 1.0], [2.0, 0.0]]))
    >>> W[0].tolist(), bool(abs(W[1, 0] - np.log(3)) < 1e-12)
    ([0.0, 0.0], True)
    """
    _validation.array(X, "X", ndim=2)
    n = X.shape[1]
    totals = X.sum(axis=1, keepdims=True)
    p = X / np.where(totals == 0, 1.0, totals)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    weight = 1.0 + plogp.sum(axis=1) / np.log(n) if n > 1 else np.ones(len(X))
    return np.log1p(X) * weight[:, None]


def rank_k(X: FloatArray, k: int) -> FloatArray:
    """The best rank-``k`` approximation of ``X`` from its SVD.

    Parameters
    ----------
    X
        Any matrix, shape ``(m, n)``.
    k
        Number of singular values kept; from ``min(m, n)`` on, the result equals ``X``.

    Returns
    -------
    numpy.ndarray
        The approximation, shape ``(m, n)``.

    Examples
    --------
    >>> X = np.diag([3.0, 2.0, 1.0])
    >>> float(np.linalg.norm(X - rank_k(X, 2)))
    1.0
    """
    _validation.integer(k, "k", minimum=1)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return np.asarray((U[:, :k] * s[:k]) @ Vt[:k])


def lsa(X: FloatArray, words: Sequence[str], k: int) -> Embeddings:
    """Word vectors ``U_k Sigma_k`` from the truncated SVD of a term-document matrix.

    The sign of each singular vector is fixed so that its largest-magnitude
    entry is positive, which makes the result deterministic.

    Parameters
    ----------
    X
        Weighted term-document matrix, one row per word.
    words
        The word of each row.
    k
        Number of latent dimensions.

    Returns
    -------
    generativeaikit.tokens.core.base.Embeddings
        ``k``-dimensional word vectors.

    References
    ----------
    S. Deerwester, S. T. Dumais, G. W. Furnas, T. K. Landauer and R. Harshman,
    "Indexing by latent semantic analysis", *Journal of the American Society
    for Information Science* 41(6) (1990), 391-407.

    Examples
    --------
    >>> e = lsa(np.array([[2.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), ["a", "b", "c"], 1)
    >>> e.dim, round(e.similarity("a", "b"), 6)
    (1, 1.0)
    """
    _validation.array(X, "X", ndim=2)
    _validation.integer(k, "k", minimum=1)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    U = U[:, :k]
    U = U * np.sign(U[np.abs(U).argmax(axis=0), np.arange(U.shape[1])])
    return Embeddings(tuple(words), U * s[:k])
