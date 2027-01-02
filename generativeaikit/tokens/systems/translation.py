"""Translation by rotation: one linear map aligns the word vectors of two languages.

Vectors trained separately on two languages have nearly the same shape, up to a
rotation. Given a small dictionary of pairs :math:`(x_i, y_i)`, the best
orthogonal map solves the Procrustes problem

.. math::

   \\min_{R^\\top R = I}\\lVert XR - Y\\rVert_F,\\qquad
   R = UV^\\top\\ \\text{with}\\ U\\Sigma V^\\top = X^\\top Y,

and it then translates words that were not in the dictionary (Mikolov et al.
2013 with an unconstrained map, Xing et al. 2015 with an orthogonal one).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.tokens.core.base import Embeddings

__all__ = ["csls", "fit_translation", "procrustes", "translate", "translation_precision"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


def procrustes(X: FloatArray, Y: FloatArray) -> FloatArray:
    """Orthogonal matrix ``R`` that makes ``X @ R`` closest to ``Y`` in least squares.

    Parameters
    ----------
    X
        Source points, shape ``(n, d)``.
    Y
        Target points, same shape, row ``i`` matching row ``i`` of ``X``.

    Returns
    -------
    numpy.ndarray
        Shape ``(d, d)``.

    References
    ----------
    P. H. Schönemann, "A generalized solution of the orthogonal Procrustes
    problem", *Psychometrika* 31 (1966), 1-10.

    Examples
    --------
    >>> X = np.array([[1.0, 0.0], [0.0, 2.0]])
    >>> Q = np.array([[0.0, 1.0], [-1.0, 0.0]])
    >>> np.allclose(procrustes(X, X @ Q), Q)
    True
    """
    _validation.array(X, "X", ndim=2)
    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have the same shape, got {X.shape} and {Y.shape}")
    U, _, Vt = np.linalg.svd(X.T @ Y)
    out: FloatArray = U @ Vt
    return out


def _normalized(emb: Embeddings) -> FloatArray:
    """Centred unit vectors, the usual preparation before a rotation is fitted."""
    V = emb.unit()
    V = V - V.mean(axis=0)
    out: FloatArray = V / np.linalg.norm(V, axis=1, keepdims=True)
    return out


def fit_translation(
    source: Embeddings,
    target: Embeddings,
    dictionary: Sequence[tuple[str, str]],
    orthogonal: bool = True,
) -> FloatArray:
    """Fit the map from source to target vectors on a seed dictionary.

    Both sets of vectors are scaled to unit length, centred and scaled again.

    Parameters
    ----------
    source
        Word vectors of the source language.
    target
        Word vectors of the target language, same dimension.
    dictionary
        Known ``(source word, target word)`` pairs.
    orthogonal
        Restrict the map to a rotation or reflection; otherwise use plain least squares.

    Returns
    -------
    numpy.ndarray
        Shape ``(dim, dim)``, applied as ``source_vectors @ map``.

    References
    ----------
    C. Xing, D. Wang, C. Liu and Y. Lin, "Normalized word embedding and
    orthogonal transform for bilingual word translation", *NAACL-HLT 2015*,
    1006-1011.

    Examples
    --------
    >>> a = Embeddings(("one", "two", "three"), np.array([[1.0, 0], [0, 1], [-1, 1]]), np.empty(0))
    >>> b = Embeddings(("uno", "dos", "tres"), a.vectors[:, ::-1], np.empty(0))
    >>> R = fit_translation(a, b, [("one", "uno"), ("two", "dos")])
    >>> np.allclose(R, [[0, 1], [1, 0]])
    True
    """
    if not dictionary:
        raise ValueError("dictionary needs at least one pair")
    X = _normalized(source)[[source.index(s) for s, _ in dictionary]]
    Y = _normalized(target)[[target.index(t) for _, t in dictionary]]
    if orthogonal:
        return procrustes(X, Y)
    out: FloatArray = np.linalg.lstsq(X, Y, rcond=None)[0]
    return out


def csls(similarity: FloatArray, k: int = 10) -> FloatArray:
    """Cross-domain similarity local scaling: cosine corrected for hubs.

    Some vectors, the hubs, are close to everything and attract wrong
    translations. CSLS subtracts from each cosine the mean cosine of both words
    with their own ``k`` nearest neighbours:
    :math:`2\\cos(x, y) - r(x) - r(y)`.

    Parameters
    ----------
    similarity
        Cosines, shape ``(n_source, n_target)``.
    k
        Neighbours in the local mean.

    Returns
    -------
    numpy.ndarray
        Same shape as ``similarity``.

    References
    ----------
    A. Conneau, G. Lample, M. Ranzato, L. Denoyer and H. Jégou, "Word
    translation without parallel data", *ICLR 2018*, arXiv:1710.04087.

    Examples
    --------
    >>> csls(np.array([[0.9, 0.8], [0.9, 0.1]]), k=1).round(1).tolist()
    [[0.0, -0.1], [0.0, -1.5]]
    """
    _validation.array(similarity, "similarity", ndim=2)
    _validation.integer(k, "k", minimum=1)
    row = np.sort(similarity, axis=1)[:, -k:].mean(axis=1, keepdims=True)
    col = np.sort(similarity, axis=0)[-k:].mean(axis=0, keepdims=True)
    out: FloatArray = 2.0 * similarity - row - col
    return out


def _scores(source: Embeddings, target: Embeddings, W: FloatArray, k_csls: int) -> FloatArray:
    mapped = _normalized(source) @ W
    mapped /= np.linalg.norm(mapped, axis=1, keepdims=True)
    S: FloatArray = mapped @ _normalized(target).T
    return csls(S, k_csls) if k_csls else S


def translate(
    source: Embeddings, target: Embeddings, W: FloatArray, word: str, k: int = 5, k_csls: int = 10
) -> list[tuple[str, float]]:
    """The ``k`` best translations of a word under a fitted map.

    Parameters
    ----------
    source
        Word vectors of the source language.
    target
        Word vectors of the target language.
    W
        Map from :func:`fit_translation`.
    word
        Source word.
    k
        Translations to return.
    k_csls
        Neighbours for :func:`csls`; 0 ranks by plain cosine.

    Returns
    -------
    list of tuple
        ``(target word, score)``, best first.

    Examples
    --------
    >>> a = Embeddings(("one", "two", "three"), np.array([[1.0, 0], [0, 1], [-1, 1]]), np.empty(0))
    >>> translate(a, a, np.eye(2), "two", k=1, k_csls=0)[0][0]
    'two'
    """
    s = _scores(source, target, W, k_csls)[source.index(word)]
    return [(target.words[j], float(s[j])) for j in np.argsort(-s, kind="stable")[:k]]


def translation_precision(
    source: Embeddings,
    target: Embeddings,
    W: FloatArray,
    pairs: Sequence[tuple[str, str]],
    k: int = 1,
    k_csls: int = 10,
) -> float:
    """Precision at ``k``: how often the right word is among the ``k`` best translations.

    Parameters
    ----------
    source
        Word vectors of the source language.
    target
        Word vectors of the target language.
    W
        Map from :func:`fit_translation`.
    pairs
        Test ``(source word, target word)`` pairs, not used to fit ``W``.
    k
        Translations that count.
    k_csls
        Neighbours for :func:`csls`; 0 ranks by plain cosine.

    Returns
    -------
    float
        Fraction of the pairs, in [0, 1].

    Examples
    --------
    >>> a = Embeddings(("one", "two", "three"), np.array([[1.0, 0], [0, 1], [-1, 1]]), np.empty(0))
    >>> translation_precision(a, a, np.eye(2), [("one", "one"), ("two", "two")])
    1.0
    """
    if not pairs:
        raise ValueError("pairs needs at least one pair")
    S = _scores(source, target, W, k_csls)[[source.index(s) for s, _ in pairs]]
    right = S[np.arange(len(pairs)), [target.index(t) for _, t in pairs]]
    return float(np.mean((right[:, None] < S).sum(axis=1) < k))
