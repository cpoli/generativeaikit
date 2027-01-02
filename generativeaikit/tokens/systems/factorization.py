"""Word2vec as matrix factorization: the score matrix that negative sampling converges to.

Skip-gram with :math:`k` negatives, summed over the corpus, depends on the
scores :math:`s_{wc} = w\\cdot c` only through the co-occurrence counts. Setting
its derivative to zero, one cell at a time, gives

.. math::

   s^*_{wc} = \\log\\frac{p(w, c)}{p(w)\\, p_n(c)} - \\log k,

the pointwise mutual information shifted by :math:`\\log k` (Levy and Goldberg
2014). Word2vec is therefore a weighted low-rank factorization of a matrix that
can be written down by counting.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.tokens.core.base import Embeddings, Vocab
from generativeaikit.tokens.systems.distributional import cooccurrence
from generativeaikit.tokens.utils.sgns import log_sigmoid

__all__ = ["factorize_sgns", "sgns_objective", "shifted_pmi", "sppmi_embeddings"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


def _noise(X: FloatArray, alpha: float) -> FloatArray:
    p = X.sum(axis=0) ** alpha
    out: FloatArray = p / p.sum()
    return out


def shifted_pmi(X: FloatArray, negatives: int = 5, alpha: float = 0.75) -> FloatArray:
    """The scores that minimize the skip-gram negative-sampling loss, from counts alone.

    Parameters
    ----------
    X
        Co-occurrence counts, shape ``(n_words, n_contexts)``, for example from
        :func:`cooccurrence`. Every row and column needs at least one count.
    negatives
        Negative samples per observed pair, ``k``.
    alpha
        Exponent of the noise distribution; word2vec uses 3/4.

    Returns
    -------
    numpy.ndarray
        Same shape as ``X``, in nats; ``-inf`` where the pair was never observed.

    References
    ----------
    O. Levy and Y. Goldberg, "Neural word embedding as implicit matrix
    factorization", *NeurIPS* 27 (2014), 2177-2185.

    Examples
    --------
    >>> S = shifted_pmi(np.array([[1.0, 1.0], [1.0, 1.0]]), negatives=5)
    >>> np.allclose(S, -np.log(5))
    True
    """
    _validation.array(X, "X", ndim=2)
    _validation.integer(negatives, "negatives", minimum=1)
    _validation.positive(alpha, "alpha")
    expected = X.sum(axis=1, keepdims=True) * _noise(X, alpha)
    if not np.all(expected > 0):
        raise ValueError("every row and column of X needs at least one count")
    with np.errstate(divide="ignore"):
        out: FloatArray = np.log(X / expected) - np.log(negatives)
    return out


def sgns_objective(S: FloatArray, X: FloatArray, negatives: int = 5, alpha: float = 0.75) -> float:
    """Expected skip-gram negative-sampling loss per pair of a score matrix.

    Parameters
    ----------
    S
        Scores :math:`w\\cdot c`, same shape as ``X``; ``-inf`` is allowed where ``X`` is zero.
    X
        Co-occurrence counts, shape ``(n_words, n_contexts)``.
    negatives
        Negative samples per observed pair.
    alpha
        Exponent of the noise distribution.

    Returns
    -------
    float
        Mean loss in nats per observed pair, with its expected negatives.

    Examples
    --------
    >>> X = np.array([[4.0, 1.0], [1.0, 4.0]])
    >>> sgns_objective(shifted_pmi(X), X) < sgns_objective(np.zeros((2, 2)), X)
    True
    """
    if S.shape != X.shape:
        raise ValueError(f"S and X must have the same shape, got {S.shape} and {X.shape}")
    expected = negatives * X.sum(axis=1, keepdims=True) * _noise(X, alpha)
    with np.errstate(invalid="ignore"):
        positive = np.where(X > 0, X * log_sigmoid(S), 0.0)
    return float(-(positive + expected * log_sigmoid(-S)).sum() / X.sum())


def factorize_sgns(
    X: FloatArray,
    dim: int,
    negatives: int = 5,
    alpha: float = 0.75,
    steps: int = 2000,
    lr: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[FloatArray, FloatArray]:
    """Minimize the expected word2vec loss directly over word and context vectors.

    This is word2vec without sampling noise: full-batch Adam on
    :func:`sgns_objective` with ``S = W @ C.T``. When ``dim`` reaches the
    vocabulary size, the scores converge to :func:`shifted_pmi`.

    Parameters
    ----------
    X
        Co-occurrence counts, shape ``(n_words, n_contexts)``.
    dim
        Vector dimension.
    negatives
        Negative samples per observed pair.
    alpha
        Exponent of the noise distribution.
    steps
        Adam steps.
    lr
        Adam step size, decayed linearly to zero.
    seed
        Initialization seed.

    Returns
    -------
    tuple of numpy.ndarray
        Word vectors ``(n_words, dim)`` and context vectors ``(n_contexts, dim)``.

    Examples
    --------
    >>> X = np.array([[4.0, 1.0], [1.0, 4.0]])
    >>> W, C = factorize_sgns(X, dim=2)
    >>> np.allclose(W @ C.T, shifted_pmi(X), atol=1e-3)
    True
    """
    _validation.array(X, "X", ndim=2)
    _validation.integer(dim, "dim", minimum=1)
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    expected = negatives * X.sum(axis=1, keepdims=True) * _noise(X, alpha)
    scale = X.shape[0] / X.sum()
    P = [rng.normal(0, 0.1, (n, dim)) for n in X.shape]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        sigma = 0.5 * (1.0 + np.tanh(0.5 * (P[0] @ P[1].T)))
        G = scale * (expected * sigma - X * (1.0 - sigma))
        for i, g in enumerate((G @ P[1], G.T @ P[0])):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g**2
            step = lr * (1.0 - (t - 1) / steps)
            P[i] -= step * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
    return P[0], P[1]


def sppmi_embeddings(
    tokens: Sequence[str], vocab: Vocab, dim: int = 24, window: int = 2, negatives: int = 5
) -> Embeddings:
    """Word vectors from a truncated SVD of the positive part of the shifted PMI.

    The matrix is ``max(shifted_pmi, 0)``, so unobserved pairs are zero rather
    than ``-inf``, and the vectors are :math:`U_d\\sqrt{\\Sigma_d}`.

    Parameters
    ----------
    tokens
        Training text, one word per item.
    vocab
        Words to embed; each must occur next to another word of the vocabulary.
    dim
        Vector dimension, at most the vocabulary size.
    window
        Context words on each side.
    negatives
        The shift, as a number of negative samples.

    Returns
    -------
    Embeddings
        One ``dim``-dimensional vector per word, with no training losses.

    Examples
    --------
    >>> from generativeaikit.tokens import build_vocab
    >>> text = "the cat ran . the dog ran . a cat sat . a dog sat .".split()
    >>> emb = sppmi_embeddings(text, build_vocab(text), dim=4, window=1, negatives=1)
    >>> emb.nearest("cat", 1)[0][0]
    'dog'
    """
    _validation.integer(dim, "dim", minimum=1)
    if dim > len(vocab):
        raise ValueError(f"dim must be at most the vocabulary size {len(vocab)}, got {dim}")
    X = cooccurrence(vocab.encode(tokens), len(vocab), window)
    U, s, _ = np.linalg.svd(np.maximum(shifted_pmi(X, negatives), 0.0))
    return Embeddings(vocab.words, U[:, :dim] * np.sqrt(s[:dim]), np.empty(0))
