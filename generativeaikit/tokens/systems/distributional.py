"""The distributional hypothesis (Harris, 1954): meaning from co-occurrence counts.

Words that occur in the same contexts tend to mean similar things. Count how
often word :math:`w` appears within a window of context word :math:`c`, then
reweight the counts by positive pointwise mutual information,

.. math::

   \\operatorname{PPMI}(w, c) = \\max\\Bigl(0,\\ \\log \\frac{P(w, c)}{P(w)\\,P_\\alpha(c)}\\Bigr),
   \\qquad P_\\alpha(c) = \\frac{\\#(c)^\\alpha}{\\sum_{c'} \\#(c')^\\alpha},

so that frequent function words stop dominating; each row of the matrix is a
sparse word vector, compared by cosine similarity. The context smoothing
:math:`\\alpha = 0.75` is from Levy, Goldberg and Dagan (2015).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.tokens.core.base import Embeddings, Vocab

__all__ = ["build_vocab", "cooccurrence", "ppmi", "ppmi_embeddings"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = np.ndarray


def build_vocab(tokens: Sequence[str], min_count: int = 1, max_size: int | None = None) -> Vocab:
    """Count words and keep the frequent ones, most frequent first (ties alphabetical).

    Parameters
    ----------
    tokens
        Words in text order.
    min_count
        Drop words that occur fewer times than this.
    max_size
        Keep at most this many words (default: no limit).

    Returns
    -------
    generativeaikit.tokens.core.base.Vocab
        The kept words and their counts.

    Examples
    --------
    >>> v = build_vocab("to be or not to be".split(), min_count=2)
    >>> v.words, v.counts.tolist()
    (('be', 'to'), [2, 2])
    """
    _validation.integer(min_count, "min_count", minimum=1)
    counts = Counter(tokens)
    kept = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
    if max_size is not None:
        _validation.integer(max_size, "max_size", minimum=1)
        kept = kept[:max_size]
    return Vocab(tuple(kept), np.array([counts[w] for w in kept], dtype=np.int64))


def cooccurrence(
    ids: ArrayLike, vocab_size: int, window: int = 2, harmonic: bool = False
) -> FloatArray:
    """Symmetric word-context counts within ``window`` positions.

    Parameters
    ----------
    ids
        Token ids, in text order.
    vocab_size
        Number of rows and columns.
    window
        Context radius.
    harmonic
        Weight a pair at distance ``d`` by ``1 / d`` (GloVe's choice) instead of 1.

    Returns
    -------
    numpy.ndarray
        Matrix ``X`` with ``X[w, c]`` the (weighted) count; ``X`` is symmetric.

    Examples
    --------
    >>> cooccurrence([0, 1, 2], 3, window=1).tolist()
    [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    """
    x = np.asarray(ids, dtype=np.int64)
    _validation.integer(vocab_size, "vocab_size", minimum=1)
    _validation.integer(window, "window", minimum=1)
    X = np.zeros((vocab_size, vocab_size))
    for d in range(1, window + 1):
        w = 1.0 / d if harmonic else 1.0
        np.add.at(X, (x[:-d], x[d:]), w)
        np.add.at(X, (x[d:], x[:-d]), w)
    return X


def ppmi(X: FloatArray, alpha: float = 0.75) -> FloatArray:
    """Positive pointwise mutual information of a count matrix, with context smoothing ``alpha``.

    Rows or columns without counts get zeros.

    Parameters
    ----------
    X
        Co-occurrence counts, shape ``(n_words, n_contexts)``, for example from
        :func:`cooccurrence`.
    alpha
        Exponent applied to the context counts; 1 is plain PPMI, and smaller values lower the
        scores of rare contexts.

    Returns
    -------
    numpy.ndarray
        Same shape as ``X``, in nats, never negative.

    References
    ----------
    O. Levy, Y. Goldberg and I. Dagan, "Improving distributional similarity
    with lessons learned from word embeddings", *TACL* 3 (2015), 211-225.

    Examples
    --------
    >>> M = ppmi(np.array([[0.0, 2.0], [2.0, 0.0]]), alpha=1.0)
    >>> bool(abs(M[0, 1] - np.log(2)) < 1e-12)
    True
    """
    _validation.array(X, "X", ndim=2)
    _validation.positive(alpha, "alpha")
    total = X.sum()
    pw = X.sum(axis=1) / total
    cpow = X.sum(axis=0) ** alpha
    pc = cpow / cpow.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((X / total) / np.outer(pw, pc))
    out: FloatArray = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
    return out


def ppmi_embeddings(tokens: Sequence[str], vocab: Vocab, window: int = 2) -> Embeddings:
    """Sparse PPMI word vectors: the rows of :func:`ppmi` of the co-occurrence matrix.

    Parameters
    ----------
    tokens
        Words in text order; out-of-vocabulary words are dropped before counting.
    vocab
        The words to embed, which are also the contexts.
    window
        Context radius, in words.

    Returns
    -------
    generativeaikit.tokens.core.base.Embeddings
        Vectors of dimension ``len(vocab)``, one coordinate per context word.

    References
    ----------
    Z. S. Harris, "Distributional structure", *Word* 10(2-3) (1954), 146-162.

    Examples
    --------
    >>> toks = "the king rules the land the queen rules the land".split()
    >>> e = ppmi_embeddings(toks, build_vocab(toks), window=1)
    >>> e.nearest("king", 1)[0][0]
    'queen'
    """
    X = cooccurrence(vocab.encode(tokens), len(vocab), window)
    return Embeddings(vocab.words, ppmi(X))
