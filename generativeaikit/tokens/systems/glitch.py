"""Glitch tokens: vocabulary entries the model never learned (Land and Bartolo, 2024).

A tokenizer and the model that uses it are usually trained on different
data. A string that was frequent in the tokenizer's corpus (a username, a
log artifact) earns its own token, but if it is rare or absent in the
model's corpus that token's embedding row never receives a gradient from the
loss. With weight decay the input row only shrinks,

.. math::

   e_v \\leftarrow (1 - \\eta\\lambda)\\, e_v \\quad\\text{(no data term)},

and every unused output row receives the same push away from the contexts
the model does see, so the unused rows end up close together. Both signals
find the under-trained tokens without running a prompt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.tokens.core.base import BigramLM, GlitchReport

__all__ = ["bigram_loss", "glitch_report", "train_bigram_lm", "train_counts"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


def train_counts(ids: ArrayLike, vocab_size: int) -> IntArray:
    """Count how often every token id occurs in ``ids``.

    Parameters
    ----------
    ids
        Token ids of the training data.
    vocab_size
        Size of the tokenizer vocabulary, including ids that never occur.

    Returns
    -------
    numpy.ndarray
        Integer counts, shape ``(vocab_size,)``; 0 marks a token the model never saw.

    Examples
    --------
    >>> train_counts([0, 2, 2], 4).tolist()
    [1, 0, 2, 0]
    """
    return np.bincount(np.asarray(ids, dtype=np.int64), minlength=vocab_size).astype(np.int64)


def _bigrams(ids: IntArray, vocab_size: int) -> FloatArray:
    C = np.zeros((vocab_size, vocab_size))
    np.add.at(C, (ids[:-1], ids[1:]), 1.0)
    return C


def bigram_loss(
    E: FloatArray, U: FloatArray, C: FloatArray
) -> tuple[float, FloatArray, FloatArray]:
    """Mean cross-entropy of bigram counts ``C`` and its gradients with respect to ``E`` and ``U``.

    With logits :math:`Z = E U^\\top`, row softmax :math:`P` and
    :math:`r_i = \\sum_j C_{ij}`, the gradient of
    :math:`-\\frac{1}{N}\\sum_{ij} C_{ij}\\log P_{ij}` is
    :math:`G = (\\operatorname{diag}(r) P - C)/N` through :math:`Z`, so
    :math:`\\nabla_E = G U` and :math:`\\nabla_U = G^\\top E`. A token that
    never occurs as a context has :math:`r_i = 0` and a zero row of
    :math:`\\nabla_E`.

    Parameters
    ----------
    E
        Input embeddings, shape ``(V, d)``.
    U
        Output embeddings, shape ``(V, d)``.
    C
        Bigram counts, shape ``(V, V)``: ``C[i, j]`` is how often token ``j`` follows token ``i``.

    Returns
    -------
    tuple
        The loss in nats per bigram, the gradient for ``E`` and the gradient for ``U``.

    Examples
    --------
    >>> E, U = np.eye(2), np.eye(2)
    >>> loss, dE, dU = bigram_loss(E, U, np.array([[0.0, 1.0], [0.0, 0.0]]))
    >>> round(loss, 4), dE[1].tolist()
    (1.3133, [0.0, 0.0])
    """
    N = C.sum()
    Z = E @ U.T
    Z = Z - Z.max(axis=1, keepdims=True)
    logP = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    loss = float(-(C * logP).sum() / N)
    G = (C.sum(axis=1, keepdims=True) * np.exp(logP) - C) / N
    return loss, G @ U, G.T @ E


def train_bigram_lm(
    ids: ArrayLike,
    vocab_size: int,
    dim: int = 16,
    steps: int = 300,
    lr: float = 0.05,
    weight_decay: float = 0.01,
    seed: int = DEFAULT_SEED,
) -> BigramLM:
    """Train ``softmax(E[x] @ U.T)`` on the bigrams of ``ids`` with AdamW.

    Full-batch: the corpus enters only through its bigram count matrix.
    Decoupled weight decay (AdamW) shrinks every row each step, so a row
    without data gradient decays geometrically.

    Parameters
    ----------
    ids
        Training token ids (at least two).
    vocab_size
        Size of the tokenizer vocabulary, including ids that never occur.
    dim
        Embedding dimension.
    steps
        Optimiser steps.
    lr
        Learning rate.
    weight_decay
        Decoupled weight-decay coefficient.
    seed
        Seed of the initial weights.

    Returns
    -------
    generativeaikit.tokens.core.base.BigramLM
        The trained embeddings and the loss curve.

    Examples
    --------
    >>> m = train_bigram_lm([0, 1, 0, 1, 0, 1], 4, dim=4, steps=50)
    >>> bool(m.losses[-1] < m.losses[0])
    True
    """
    x = np.asarray(ids, dtype=np.int64)
    _validation.integer(vocab_size, "vocab_size", minimum=1)
    _validation.integer(dim, "dim", minimum=1)
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    if len(x) < 2:
        raise ValueError("ids must hold at least two tokens")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    C = _bigrams(x, vocab_size)
    params = [rng.normal(0.0, 0.5, (vocab_size, dim)) for _ in range(2)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, losses = 0.9, 0.999, []
    for t in range(1, steps + 1):
        loss, *grads = bigram_loss(params[0], params[1], C)
        losses.append(loss)
        for p, g, mi, vi in zip(params, grads, m, v, strict=True):
            mi *= b1
            mi += (1 - b1) * g
            vi *= b2
            vi += (1 - b2) * g * g
            p *= 1 - lr * weight_decay
            p -= lr * (mi / (1 - b1**t)) / (np.sqrt(vi / (1 - b2**t)) + 1e-8)
    return BigramLM(params[0], params[1], np.array(losses))


def glitch_report(
    model: BigramLM, counts: ArrayLike, reference: ArrayLike, k: int = 10
) -> GlitchReport:
    """Flag the ``k`` tokens whose unembedding looks most like known-unused tokens.

    Following Land and Bartolo, the mean unembedding row is removed and each
    row is scored by its cosine similarity to the mean of the ``reference``
    rows (tokens known to be unused, such as reserved ids). The reference ids
    themselves are never flagged.

    Parameters
    ----------
    model
        The trained model.
    counts
        :func:`train_counts` of the model's training data.
    reference
        Ids known to be absent from training.
    k
        Number of tokens to flag.

    Returns
    -------
    generativeaikit.tokens.core.base.GlitchReport
        Indicators for every token and the flagged ids.

    References
    ----------
    S. Land and M. Bartolo, "Fishing for Magikarp: automatically detecting
    under-trained tokens in large language models", *EMNLP* 2024, 11631-11646.

    Examples
    --------
    >>> m = train_bigram_lm([0, 1, 2, 0, 1, 2] * 5, 6, dim=4, steps=100)
    >>> r = glitch_report(m, train_counts([0, 1, 2], 6), reference=[5], k=2)
    >>> sorted(r.flagged.tolist()), r.precision([3, 4])
    ([3, 4], 1.0)
    """
    ref = np.asarray(reference, dtype=np.int64)
    _validation.integer(k, "k", minimum=1)
    if len(ref) == 0:
        raise ValueError("reference must name at least one unused token")
    U = model.unembed - model.unembed.mean(axis=0)
    direction = U[ref].mean(axis=0)
    norms = np.linalg.norm(U, axis=1) * np.linalg.norm(direction)
    score = (U @ direction) / np.where(norms == 0, 1.0, norms)
    candidates = np.setdiff1d(np.arange(len(U)), ref)
    order = candidates[np.argsort(-score[candidates], kind="stable")]
    return GlitchReport(
        np.asarray(counts, dtype=np.int64),
        np.linalg.norm(model.embed, axis=1),
        score,
        order[:k].astype(np.int64),
    )
