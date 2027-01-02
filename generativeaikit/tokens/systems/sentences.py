"""Vectors for whole texts: paragraph vectors and siamese sentence embeddings.

A paragraph vector :math:`d` is trained like a word vector: it predicts the
words of its own text by negative sampling (Le and Mikolov 2014, in the
distributed bag-of-words form),

.. math::

   \\ell = -\\log\\sigma(d\\cdot o_w)
   - \\sum_{j=1}^{k}\\mathbb{E}_{n\\sim p_n}\\log\\sigma(-d\\cdot o_n).

Sentence-BERT (Reimers and Gurevych 2019) instead pools word vectors and trains
the pooled vector on labelled pairs, with the same encoder on both sides, so
that the cosine itself measures whether two sentences match.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.tokens.utils.sgns import negative_sampling

__all__ = ["mean_pool", "paragraph_vectors", "train_siamese"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


def paragraph_vectors(
    docs: Sequence[ArrayLike],
    vocab_size: int,
    dim: int = 16,
    negatives: int = 5,
    epochs: int = 20,
    lr: float = 0.05,
    batch: int = 64,
    seed: int = DEFAULT_SEED,
) -> tuple[FloatArray, FloatArray]:
    """Learn one vector per document by predicting its words (PV-DBOW, or doc2vec).

    Parameters
    ----------
    docs
        Documents, each a sequence of word ids.
    vocab_size
        Number of words.
    dim
        Vector dimension.
    negatives
        Noise words per observed word, drawn from the unigram distribution to the power 3/4.
    epochs
        Passes over the documents.
    lr
        Initial learning rate, decayed linearly to zero.
    batch
        ``(document, word)`` pairs per step.
    seed
        Seed of the initialization, the order and the noise.

    Returns
    -------
    tuple of numpy.ndarray
        Document vectors ``(n_docs, dim)`` and the mean loss of each epoch.

    References
    ----------
    Q. Le and T. Mikolov, "Distributed representations of sentences and
    documents", *ICML 2014*, PMLR 32(2), 1188-1196.

    Examples
    --------
    >>> D, losses = paragraph_vectors([[0, 1, 0], [2, 3, 3], [1, 0, 1]], 4, dim=4, epochs=100)
    >>> bool(D[0] @ D[2] > D[0] @ D[1])
    True
    """
    for value, name in ((vocab_size, "vocab_size"), (dim, "dim"), (epochs, "epochs")):
        _validation.integer(value, name, minimum=1)
    _validation.integer(negatives, "negatives", minimum=1)
    _validation.positive(lr, "lr")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    words = np.concatenate([np.asarray(d, dtype=np.int64) for d in docs])
    owner = np.repeat(np.arange(len(docs)), [len(np.asarray(d)) for d in docs])
    p = np.bincount(words, minlength=vocab_size) ** 0.75
    p = p / p.sum()
    D = rng.uniform(-0.5 / dim, 0.5 / dim, (len(docs), dim))
    O = np.zeros((vocab_size, dim))
    total, seen, losses = epochs * len(words), 0, []
    for _ in range(epochs):
        perm, loss_sum = rng.permutation(len(words)), 0.0
        for start in range(0, len(perm), batch):
            b = perm[start : start + batch]
            out = np.column_stack([words[b], rng.choice(vocab_size, (len(b), negatives), p=p)])
            loss, dd, dout = negative_sampling(D[owner[b]], O[out])
            step = lr * (1.0 - seen / total)
            np.add.at(D, owner[b], -step * dd)
            np.add.at(O, out, -step * dout)
            loss_sum += loss
            seen += len(b)
        losses.append(loss_sum / len(words))
    return D, np.array(losses)


def mean_pool(sentences: Sequence[ArrayLike], vectors: FloatArray) -> FloatArray:
    """Sentence vectors as the unit-length mean of their word vectors.

    Parameters
    ----------
    sentences
        Sentences, each a non-empty sequence of word ids.
    vectors
        Word vectors, shape ``(vocab_size, dim)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_sentences, dim)``.

    Examples
    --------
    >>> mean_pool([[0, 1], [0]], np.array([[3.0, 0.0], [-3.0, 2.0]])).tolist()
    [[0.0, 1.0], [1.0, 0.0]]
    """
    M = np.stack([vectors[np.asarray(s, dtype=np.int64)].mean(axis=0) for s in sentences])
    out: FloatArray = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    return out


def train_siamese(
    sentences: Sequence[ArrayLike],
    pairs: ArrayLike,
    labels: ArrayLike,
    vectors: FloatArray,
    steps: int = 300,
    lr: float = 0.02,
) -> tuple[FloatArray, FloatArray]:
    """Fine-tune word vectors so that the cosine of two pooled sentences matches a label.

    Both sentences go through the same encoder, here :func:`mean_pool`, and the
    loss is the squared error of the cosine, the regression objective of
    Sentence-BERT. The BERT encoder is replaced by the table of word vectors.

    Parameters
    ----------
    sentences
        Sentences, each a non-empty sequence of word ids.
    pairs
        Indices of the two sentences of each training pair, shape ``(n_pairs, 2)``.
    labels
        Target cosine of each pair, in [-1, 1].
    vectors
        Starting word vectors, shape ``(vocab_size, dim)``; not modified.
    steps
        Full-batch Adam steps.
    lr
        Adam step size.

    Returns
    -------
    tuple of numpy.ndarray
        Fine-tuned word vectors and the loss at each step.

    References
    ----------
    N. Reimers and I. Gurevych, "Sentence-BERT: sentence embeddings using
    siamese BERT-networks", *EMNLP-IJCNLP 2019*, 3982-3992.

    Examples
    --------
    >>> V = np.random.default_rng(0).normal(size=(3, 4))
    >>> W, losses = train_siamese([[0], [1], [2]], [[0, 1], [0, 2]], [1.0, 0.0], V)
    >>> bool(losses[-1] < 1e-3)
    True
    """
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    ij, y = np.asarray(pairs, dtype=np.int64), np.asarray(labels, dtype=float)
    if ij.shape != (len(y), 2):
        raise ValueError(f"pairs must have shape ({len(y)}, 2), got {ij.shape}")
    bag = np.zeros((len(sentences), len(vectors)))
    for s, words in enumerate(sentences):
        w = np.asarray(words, dtype=np.int64)
        np.add.at(bag[s], w, 1.0 / len(w))
    V = vectors.astype(float).copy()
    m, v, losses = np.zeros_like(V), np.zeros_like(V), []
    for t in range(1, steps + 1):
        M = bag @ V
        norm = np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
        U = M / norm
        a, b = U[ij[:, 0]], U[ij[:, 1]]
        cos = (a * b).sum(axis=1)
        err = (2.0 * (cos - y) / len(y))[:, None]
        dU = np.zeros_like(U)
        np.add.at(dU, ij[:, 0], err * (b - cos[:, None] * a))
        np.add.at(dU, ij[:, 1], err * (a - cos[:, None] * b))
        g = bag.T @ (dU / norm)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
        V -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        losses.append(float(np.mean((cos - y) ** 2)))
    return V, np.array(losses)
