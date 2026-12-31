"""The modality gap (Liang et al., 2022): after contrastive training, images and texts still
occupy separate regions of the space they are said to share.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.multimodal.core.base import FloatArray

__all__ = ["cone_cosine", "matching_accuracy", "modality_gap", "shift_along_gap"]


def _unit(x: FloatArray, name: str) -> FloatArray:
    a = _validation.array(x, name, ndim=2)
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    if (norm == 0).any():
        raise ValueError(f"{name} must not have a zero row")
    return np.asarray(a / norm, dtype=np.float64)


def modality_gap(x: FloatArray, y: FloatArray) -> float:
    """Distance between the mean image embedding and the mean text embedding.

    .. math::

       \\Delta = \\Big\\lVert \\frac{1}{n} \\sum_i x_i - \\frac{1}{m} \\sum_j y_j
       \\Big\\rVert, \\qquad \\lVert x_i \\rVert = \\lVert y_j \\rVert = 1.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` embeddings of one modality, normalized here.
    y : numpy.ndarray
        ``(m, d)`` embeddings of the other.

    Returns
    -------
    float
        Between 0 (same centre) and 2 (two opposite points).

    References
    ----------
    Liang, W., Zhang, Y., Kwon, Y., Yeung, S. and Zou, J. (2022). Mind the gap:
    understanding the modality gap in multi-modal contrastive representation learning.
    NeurIPS. arXiv:2203.02053.

    Examples
    --------
    >>> modality_gap(np.array([[2.0, 0.0]]), np.array([[-1.0, 0.0]]))
    2.0
    """
    a, b = _unit(x, "x"), _unit(y, "y")
    return float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))


def cone_cosine(x: FloatArray) -> float:
    """Mean cosine between two different embeddings of one modality.

    It is near 0 when the embeddings spread over the sphere and near 1 when they fill a
    narrow cone.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` embeddings, ``n`` at least 2.

    Returns
    -------
    float
        The mean over all pairs.

    Examples
    --------
    >>> cone_cosine(np.eye(3))
    0.0
    """
    a = _unit(x, "x")
    n = len(a)
    if n < 2:
        raise ValueError("x must have at least 2 rows")
    total = a.sum(axis=0)
    return float((total @ total - n) / (n * (n - 1)))


def shift_along_gap(x: FloatArray, y: FloatArray, amount: float) -> tuple[FloatArray, FloatArray]:
    """Move both modalities along the line between their means, then renormalize.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` embeddings of one modality.
    y : numpy.ndarray
        ``(m, d)`` embeddings of the other.
    amount : float
        Share of the gap to close: 0 changes nothing, 1 makes the means meet before the
        renormalization, and a negative value widens the gap.

    Returns
    -------
    x_shifted : numpy.ndarray
        ``(n, d)`` unit vectors.
    y_shifted : numpy.ndarray
        ``(m, d)`` unit vectors.

    Examples
    --------
    >>> x, y = np.array([[1.0, 0.1], [1.0, -0.1]]), np.array([[-1.0, 0.1], [-1.0, -0.1]])
    >>> a, b = shift_along_gap(x, y, 1.0)
    >>> round(modality_gap(a, b), 6)
    0.0
    """
    a, b = _unit(x, "x"), _unit(y, "y")
    half = 0.5 * amount * (b.mean(axis=0) - a.mean(axis=0))
    return _unit(a + half, "x"), _unit(b - half, "y")


def matching_accuracy(x: FloatArray, y: FloatArray, group: FloatArray) -> float:
    """How often the most similar ``y`` belongs to the same group as the query ``x``.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` query embeddings.
    y : numpy.ndarray
        ``(n, d)`` candidate embeddings, paired with ``x``.
    group : numpy.ndarray
        ``(n,)`` label of each pair; two pairs with the same label are interchangeable.

    Returns
    -------
    float
        Fraction of the queries matched correctly.

    Examples
    --------
    >>> matching_accuracy(np.eye(3), np.eye(3), np.arange(3))
    1.0
    """
    a, b = _unit(x, "x"), _unit(y, "y")
    g = _validation.array(group, "group", shape=(len(a),))
    return float(np.mean(g[np.argmax(a @ b.T, axis=1)] == g))
