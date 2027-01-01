"""GloVe (Pennington, Socher and Manning, 2014): global vectors from weighted log counts.

Ratios of co-occurrence probabilities carry meaning, so GloVe fits word
vector :math:`w_i`, context vector :math:`\\tilde w_j` and two biases to the
logarithm of every non-zero count :math:`X_{ij}`, by weighted least squares:

.. math::

   J = \\sum_{X_{ij} > 0} f(X_{ij})
       \\bigl(w_i^\\top \\tilde w_j + b_i + \\tilde b_j - \\log X_{ij}\\bigr)^2,
   \\qquad f(x) = \\min\\bigl(1, (x / x_{\\max})^{3/4}\\bigr).

The weight :math:`f` stops rare, noisy pairs from counting as much as
frequent ones and caps the most frequent. The word vector is
:math:`w + \\tilde w`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.tokens.core.base import Embeddings

__all__ = ["glove_loss", "glove_weight", "train_glove"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


def glove_weight(x: ArrayLike, x_max: float = 100.0, alpha: float = 0.75) -> FloatArray:
    """The GloVe weighting function ``min(1, (x / x_max) ** alpha)``.

    Parameters
    ----------
    x
        Co-occurrence counts, any shape.
    x_max
        Count from which the weight is 1.
    alpha
        Exponent below ``x_max``; smaller values give rare pairs more weight.

    Returns
    -------
    numpy.ndarray
        Weights in ``[0, 1]``, same shape as ``x``; a zero count has weight 0.

    Examples
    --------
    >>> glove_weight([0.0, 50.0, 200.0], x_max=100.0, alpha=1.0).tolist()
    [0.0, 0.5, 1.0]
    """
    weight: FloatArray = np.minimum(1.0, (np.asarray(x, dtype=float) / x_max) ** alpha)
    return weight


def glove_loss(
    W: FloatArray,
    C: FloatArray,
    b: FloatArray,
    c: FloatArray,
    i: IntArray,
    j: IntArray,
    x: FloatArray,
    weight: FloatArray,
) -> tuple[float, FloatArray, FloatArray, FloatArray, FloatArray]:
    """The GloVe objective over pairs ``(i, j)`` with counts ``x``, and its gradients.

    With residual :math:`r = w_i^\\top \\tilde w_j + b_i + \\tilde b_j - \\log x`,
    each pair adds :math:`f r^2`, and :math:`2 f r` flows to
    :math:`\\tilde w_j` (times :math:`w_i`), :math:`w_i` (times
    :math:`\\tilde w_j`) and both biases.

    Parameters
    ----------
    W
        Word vectors, shape ``(V, d)``.
    C
        Context vectors, shape ``(V, d)``.
    b, c
        Word and context biases, shape ``(V,)`` each.
    i, j
        Word and context ids of the pairs, shape ``(P,)`` each.
    x
        Co-occurrence count of each pair, positive, shape ``(P,)``.
    weight
        Weight :math:`f` of each pair, shape ``(P,)``, from :func:`glove_weight`.

    Returns
    -------
    tuple
        The loss and the gradients for ``W``, ``C``, ``b`` and ``c``.

    Examples
    --------
    >>> z = np.zeros((2, 1))
    >>> loss, *_ = glove_loss(z, z, np.zeros(2), np.zeros(2), np.array([0]), np.array([1]),
    ...                       np.array([np.e]), np.array([1.0]))
    >>> round(loss, 10)
    1.0
    """
    r = (W[i] * C[j]).sum(axis=1) + b[i] + c[j] - np.log(x)
    g = 2.0 * weight * r
    dW, dC, db, dc = np.zeros_like(W), np.zeros_like(C), np.zeros_like(b), np.zeros_like(c)
    np.add.at(dW, i, g[:, None] * C[j])
    np.add.at(dC, j, g[:, None] * W[i])
    np.add.at(db, i, g)
    np.add.at(dc, j, g)
    return float((weight * r * r).sum()), dW, dC, db, dc


def train_glove(
    X: FloatArray,
    words: Sequence[str],
    dim: int = 24,
    epochs: int = 50,
    lr: float = 0.05,
    x_max: float = 100.0,
    alpha: float = 0.75,
    batch: int = 4096,
    seed: int = DEFAULT_SEED,
) -> Embeddings:
    """Fit GloVe vectors to a co-occurrence matrix with AdaGrad, as the reference code does.

    Parameters
    ----------
    X
        Co-occurrence counts (for example
        :func:`~generativeaikit.tokens.systems.distributional.cooccurrence` with
        ``harmonic=True``); only non-zero entries are used.
    words
        The word of each row.
    dim
        Vector dimension.
    epochs
        Passes over the non-zero entries.
    lr
        AdaGrad learning rate.
    x_max, alpha
        Parameters of :func:`glove_weight`.
    batch
        Entries per update.
    seed
        Seed of initialisation and shuffling.

    Returns
    -------
    generativeaikit.tokens.core.base.Embeddings
        ``W + C`` with the mean weighted squared error of each epoch.

    References
    ----------
    J. Pennington, R. Socher and C. D. Manning, "GloVe: global vectors for
    word representation", *EMNLP* 2014, 1532-1543.

    Examples
    --------
    >>> X = np.array([[0.0, 8.0, 1.0], [8.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    >>> e = train_glove(X, ["a", "b", "c"], dim=2, epochs=200, x_max=10.0)
    >>> bool(e.losses[-1] < 0.1 * e.losses[0])
    True
    """
    _validation.array(X, "X", ndim=2)
    _validation.integer(dim, "dim", minimum=1)
    _validation.integer(epochs, "epochs", minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    _validation.positive(lr, "lr")
    _validation.seed(seed)
    if len(words) != X.shape[0]:
        raise ValueError("words must name every row of X")
    rng = np.random.default_rng(seed)
    i, j = np.nonzero(X)
    x = X[i, j]
    weight = glove_weight(x, x_max, alpha)
    V = X.shape[0]
    params: list[FloatArray] = [rng.uniform(-0.5 / dim, 0.5 / dim, (V, dim)) for _ in range(2)]
    params += [np.zeros(V), np.zeros(V)]
    sq = [np.ones_like(p) for p in params]
    losses = []
    for _ in range(epochs):
        perm = rng.permutation(len(x))
        total = 0.0
        for start in range(0, len(perm), batch):
            s = perm[start : start + batch]
            W, C, b, c = params
            loss, *grads = glove_loss(W, C, b, c, i[s], j[s], x[s], weight[s])
            total += loss
            for p, g, h in zip(params, grads, sq, strict=True):
                h += g * g
                p -= lr * g / np.sqrt(h)
        losses.append(total / max(len(x), 1))
    return Embeddings(tuple(words), params[0] + params[1], np.array(losses))
