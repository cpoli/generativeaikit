"""The skip-gram negative-sampling objective and trainer shared by word2vec and fastText."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = ["keep_probability", "log_sigmoid", "negative_sampling", "skipgram_pairs", "train_sgns"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


def log_sigmoid(x: FloatArray) -> FloatArray:
    """``log(1 / (1 + exp(-x)))`` without overflow.

    Parameters
    ----------
    x
        Logits, any shape.

    Returns
    -------
    numpy.ndarray
        Same shape as ``x``, always negative.

    Examples
    --------
    >>> import numpy as np
    >>> bool(abs(log_sigmoid(np.array([0.0]))[0] - np.log(0.5)) < 1e-12)
    True
    """
    out: FloatArray = -np.logaddexp(0.0, -x)
    return out


def negative_sampling(h: FloatArray, out: FloatArray) -> tuple[float, FloatArray, FloatArray]:
    """Summed SGNS loss of a batch, with its gradients.

    For each row ``b``, ``out[b, 0]`` is the true context vector and
    ``out[b, 1:]`` are the negatives:
    :math:`\\ell_b = -\\log\\sigma(h_b\\cdot o_{b0})
    - \\sum_{k\\ge 1}\\log\\sigma(-h_b\\cdot o_{bk})`.
    With :math:`y = (1, 0, \\dots, 0)`, the gradients are
    :math:`\\partial\\ell/\\partial h_b = \\sum_k (\\sigma(s_{bk}) - y_k) o_{bk}` and
    :math:`\\partial\\ell/\\partial o_{bk} = (\\sigma(s_{bk}) - y_k) h_b`.

    Parameters
    ----------
    h
        Input vectors, shape ``(B, d)``.
    out
        Output vectors, shape ``(B, 1 + K, d)``.

    Returns
    -------
    tuple
        The loss, the gradient for ``h`` and the gradient for ``out``.

    Examples
    --------
    >>> import numpy as np
    >>> loss, dh, dout = negative_sampling(np.zeros((1, 2)), np.zeros((1, 3, 2)))
    >>> bool(abs(loss - 3 * np.log(2)) < 1e-12)
    True
    """
    s = np.einsum("bd,bkd->bk", h, out)
    sign = np.full(s.shape[1], -1.0)
    sign[0] = 1.0
    loss = float(-log_sigmoid(sign * s).sum())
    y = (sign > 0).astype(float)
    g = 0.5 * (1.0 + np.tanh(0.5 * s)) - y
    return loss, np.einsum("bk,bkd->bd", g, out), g[:, :, None] * h[:, None, :]


def keep_probability(counts: ArrayLike, t: float) -> FloatArray:
    """Probability of keeping each word under word2vec's frequent-word subsampling.

    With relative frequency :math:`f`, the released word2vec code keeps a
    word with probability :math:`\\min(1, \\sqrt{t/f} + t/f)`; ``t = 0``
    disables subsampling.

    Parameters
    ----------
    counts
        Count of each word in the training text.
    t
        Threshold on the relative frequency; words much more frequent than ``t`` are mostly
        dropped.

    Returns
    -------
    numpy.ndarray
        One probability per word, same shape as ``counts``.

    Examples
    --------
    >>> keep_probability([1, 99], 0.0).tolist()
    [1.0, 1.0]
    >>> bool(keep_probability([1, 99], 0.01)[1] < 0.2)
    True
    """
    c = np.asarray(counts, dtype=float)
    if t == 0:
        return np.ones_like(c)
    _validation.positive(t, "t")
    r = t / np.where(c > 0, c / c.sum(), 1.0)
    out: FloatArray = np.minimum(1.0, np.sqrt(r) + r)
    return out


def skipgram_pairs(ids: ArrayLike, window: int) -> tuple[IntArray, IntArray]:
    """Every (center, context) pair at distance at most ``window``.

    Parameters
    ----------
    ids
        Word ids in text order.
    window
        Largest distance between the two words.

    Returns
    -------
    tuple of numpy.ndarray
        The center ids and the context ids, two arrays of equal length. Each pair of positions
        appears twice, once in each direction.

    Examples
    --------
    >>> c, o = skipgram_pairs([5, 6, 7], 1)
    >>> sorted(zip(c.tolist(), o.tolist(), strict=True))
    [(5, 6), (6, 5), (6, 7), (7, 6)]
    """
    x = np.asarray(ids, dtype=np.int64)
    _validation.integer(window, "window", minimum=1)
    centers, contexts = [], []
    for d in range(1, window + 1):
        centers += [x[:-d], x[d:]]
        contexts += [x[d:], x[:-d]]
    return np.concatenate(centers), np.concatenate(contexts)


def train_sgns(
    ids: ArrayLike,
    rows: Sequence[Sequence[int]],
    n_input: int,
    dim: int,
    window: int,
    negatives: int,
    epochs: int,
    lr: float,
    batch: int,
    subsample: float,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    """Train skip-gram with negative sampling; a word's input vector is the mean of its rows.

    word2vec gives word ``w`` the single row ``[w]``; fastText adds the rows
    of its hashed character n-grams. Negatives are drawn from the unigram
    distribution raised to the power 3/4, and the learning rate decays
    linearly to zero over training, as in the word2vec code.

    Parameters
    ----------
    ids
        Training word ids in ``range(len(rows))``.
    rows
        Input-matrix rows of each word.
    n_input
        Number of rows in the input matrix.
    dim
        Vector dimension.
    window
        Context radius.
    negatives
        Negatives per positive pair.
    epochs
        Passes over the data.
    lr
        Initial learning rate.
    batch
        Pairs per update.
    subsample
        The threshold ``t`` of :func:`keep_probability`.
    rng
        Source of every random choice.

    Returns
    -------
    tuple
        The input matrix and the mean loss per pair of each epoch.
    """
    x = np.asarray(ids, dtype=np.int64)
    for value, label in ((dim, "dim"), (negatives, "negatives"), (epochs, "epochs")):
        _validation.integer(value, label, minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    _validation.positive(lr, "lr")
    V = len(rows)
    counts = np.bincount(x, minlength=V)
    keep = keep_probability(counts, subsample)
    noise = np.cumsum(counts**0.75 / (counts**0.75).sum())
    width = max(len(r) for r in rows)
    R = np.zeros((V, width), dtype=np.int64)
    M = np.zeros((V, width))
    for w, r in enumerate(rows):
        R[w, : len(r)] = r
        M[w, : len(r)] = 1.0
    L = M.sum(axis=1)
    W_in = rng.uniform(-0.5 / dim, 0.5 / dim, (n_input, dim))
    W_out = np.zeros((V, dim))
    epoch_pairs = [skipgram_pairs(x[rng.random(len(x)) < keep[x]], window) for _ in range(epochs)]
    total = sum(len(c) for c, _ in epoch_pairs)
    seen, losses = 0, []
    for centers, contexts in epoch_pairs:
        perm = rng.permutation(len(centers))
        epoch_loss = 0.0
        for start in range(0, len(perm), batch):
            b = perm[start : start + batch]
            c = centers[b]
            neg = np.searchsorted(noise, rng.random((len(b), negatives)), side="right")
            out = np.column_stack([contexts[b], np.minimum(neg, V - 1)])
            mask = M[c][:, :, None]
            h = (W_in[R[c]] * mask).sum(axis=1) / L[c][:, None]
            loss, dh, dout = negative_sampling(h, W_out[out])
            step = lr * max(1.0 - seen / total, 1e-4)
            np.add.at(W_out, out, -step * dout)
            np.add.at(W_in, R[c], -step * (dh / L[c][:, None])[:, None, :] * mask)
            epoch_loss += loss
            seen += len(b)
        losses.append(epoch_loss / max(len(perm), 1))
    return W_in, np.array(losses)
