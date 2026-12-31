"""BERTScore with static co-occurrence embeddings instead of BERT.

Word vectors come from a positive-PMI co-occurrence matrix factorised by SVD. A
``context`` weight mixes each token's vector with its neighbours', a crude stand-in
for the contextual embeddings of a transformer.

T. Zhang, V. Kishore, F. Wu, K. Q. Weinberger and Y. Artzi, "BERTScore: evaluating
text generation with BERT", *ICLR* (2020; arXiv:1904.09675, 2019).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import BertScore, WordEmbeddings
from generativeaikit.evaluation.utils.text import words

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray

__all__ = ["bertscore", "cooccurrence_embeddings", "idf_weights", "token_similarity"]


def cooccurrence_embeddings(
    text: str, vocab_size: int = 500, dim: int = 32, window: int = 2
) -> WordEmbeddings:
    """PPMI-SVD word vectors for the ``vocab_size`` most frequent words of ``text``.

    Parameters
    ----------
    text : str
        Training text, split by :func:`words`.
    vocab_size : int, default 500
        Number of words to keep, the most frequent first.
    dim : int, default 32
        Length of each vector; at most the number of words kept.
    window : int, default 2
        Two words co-occur when at most this many positions apart.

    Returns
    -------
    WordEmbeddings
        The words and their unit vectors, ``(words, dim)``.
    """
    v.integer(vocab_size, "vocab_size", 2)
    v.integer(dim, "dim", 1)
    v.integer(window, "window", 1)
    tokens = words(text)
    freq = Counter(tokens)
    vocab = tuple(w for w, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:vocab_size])
    if dim > len(vocab):
        raise ValueError("dim cannot exceed the vocabulary size")
    index = {w: i for i, w in enumerate(vocab)}
    ids = np.array([index.get(t, -1) for t in tokens])
    C = np.zeros((len(vocab), len(vocab)))
    for off in range(1, window + 1):
        a, b = ids[:-off], ids[off:]
        keep = (a >= 0) & (b >= 0)
        np.add.at(C, (a[keep], b[keep]), 1.0)
    C = C + C.T
    total = C.sum()
    row = C.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(C * total / (row * row.T))
    ppmi = np.where(np.isfinite(pmi), np.maximum(pmi, 0.0), 0.0)
    U, S, _ = np.linalg.svd(ppmi)
    vec = U[:, :dim] * np.sqrt(S[:dim])
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    return WordEmbeddings(vocab, vec)


def _vectors(emb: WordEmbeddings, tokens: Sequence[str], context: float) -> FloatArray:
    index = emb.index()
    vec = np.array(
        [emb.vectors[index[t]] if t in index else np.zeros(emb.vectors.shape[1]) for t in tokens]
    )
    if context and len(tokens) > 1:
        padded = np.vstack([vec[:1] * 0, vec, vec[:1] * 0])
        neighbours = (padded[:-2] + padded[2:]) / 2
        vec = (1 - context) * vec + context * neighbours
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    return vec


def token_similarity(
    emb: WordEmbeddings, candidate: Sequence[str], reference: Sequence[str], context: float = 0.0
) -> FloatArray:
    """Cosine similarities, shape ``(len(candidate), len(reference))``.

    An out-of-vocabulary token has a zero vector, so without ``context`` it matches only
    an identical token (similarity 1). With ``context`` it takes on the vectors of its
    neighbours and can match other tokens too.

    Parameters
    ----------
    emb : WordEmbeddings
        Word vectors.
    candidate : sequence of str
        Tokens of the text to score.
    reference : sequence of str
        Tokens of the reference.
    context : float, default 0.0
        Share of the neighbouring tokens mixed into each vector, from 0 to 1.

    Returns
    -------
    numpy.ndarray
        ``(len(candidate), len(reference))`` similarities from -1 to 1.
    """
    v.probability(context, "context")
    sim = _vectors(emb, candidate, context) @ _vectors(emb, reference, context).T
    index = emb.index()
    for i, c in enumerate(candidate):
        if c not in index:
            for j, r in enumerate(reference):
                if r == c:
                    sim[i, j] = 1.0
    return np.asarray(sim, dtype=np.float64)


def idf_weights(documents: Sequence[Sequence[str]]) -> dict[str, float]:
    """Smoothed inverse document frequency :math:`\\log\\frac{M + 1}{\\mathrm{df}(w) + 1}`.

    Parameters
    ----------
    documents : sequence of sequence of str
        Tokens of each document.

    Returns
    -------
    dict of str to float
        Weight of each word; 0 for a word that is in every document.

    Examples
    --------
    >>> idf_weights([["a", "b"], ["a"]])["b"]  # doctest: +ELLIPSIS
    0.405...
    """
    df: Counter[str] = Counter()
    for doc in documents:
        df.update(set(doc))
    m = len(documents)
    return {w: float(np.log((m + 1) / (c + 1))) for w, c in df.items()}


def bertscore(
    candidate: Sequence[str],
    reference: Sequence[str],
    embeddings: WordEmbeddings,
    idf: Mapping[str, float] | None = None,
    context: float = 0.0,
) -> BertScore:
    """Greedy-matching BERTScore.

    .. math::

       R = \\frac{\\sum_{r} w(r) \\max_c \\cos(r, c)}{\\sum_r w(r)}, \\qquad
       P = \\frac{\\sum_{c} w(c) \\max_r \\cos(r, c)}{\\sum_c w(c)},

    with :math:`w` the idf weight (1 without ``idf``; an unseen word gets the largest
    weight) and :math:`F_1` their harmonic mean.

    Parameters
    ----------
    candidate : sequence of str
        Tokens of the text to score.
    reference : sequence of str
        Tokens of the reference.
    embeddings : WordEmbeddings
        Word vectors.
    idf : dict of str to float, optional
        Word weights from :func:`idf_weights`; all words count equally by default.
    context : float, default 0.0
        Share of the neighbouring tokens mixed into each vector, from 0 to 1.

    Returns
    -------
    BertScore
        Precision, recall, F1 and the similarity matrix.
    """
    if not candidate or not reference:
        raise ValueError("candidate and reference must be non-empty")
    sim = token_similarity(embeddings, candidate, reference, context)
    top = max(idf.values()) if idf else 1.0

    def weight(tokens: Sequence[str]) -> FloatArray:
        if idf is None:
            return np.ones(len(tokens))
        return np.array([idf.get(t, top) for t in tokens])

    wc, wr = weight(candidate), weight(reference)
    precision = float((wc * sim.max(1)).sum() / wc.sum())
    recall = float((wr * sim.max(0)).sum() / wr.sum())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return BertScore(precision, recall, float(f1), sim)
