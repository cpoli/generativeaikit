"""Canonical correlation analysis (Hotelling, 1936): the directions in which two sets of
variables, measured on the same items, agree the most. It gives images and captions a
shared space with linear algebra alone.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.multimodal.core.base import CCAResult, FloatArray, ImageText
from generativeaikit.multimodal.systems.pairs import CAPTION_WORDS

__all__ = ["caption_counts", "cca", "cca_from_covariance", "cca_retrieval"]


def _inverse_root(c: FloatArray, reg: float) -> FloatArray:
    values, vectors = np.linalg.eigh(c + reg * np.eye(len(c)))
    keep = values > 1e-10 * max(float(values[-1]), 1e-300)
    v = vectors[:, keep]
    return np.asarray((v / np.sqrt(values[keep])) @ v.T, dtype=np.float64)


def cca_from_covariance(
    cxx: FloatArray, cxy: FloatArray, cyy: FloatArray, k: int | None = None, reg: float = 0.0
) -> CCAResult:
    """Canonical correlations of two sets of variables, from their covariances.

    The singular values of the whitened cross-covariance
    :math:`C_{xx}^{-1/2} C_{xy} C_{yy}^{-1/2}` are the canonical correlations, and its
    singular vectors, mapped back, are the directions.

    Parameters
    ----------
    cxx : numpy.ndarray
        ``(p, p)`` covariance, or correlation, of the first set.
    cxy : numpy.ndarray
        ``(p, q)`` covariance between the sets.
    cyy : numpy.ndarray
        ``(q, q)`` covariance of the second set.
    k : int, optional
        Number of directions, by default ``min(p, q)``.
    reg : float, default 0.0
        Added to the diagonals of ``cxx`` and ``cyy``. Directions without any variance are
        ignored either way.

    Returns
    -------
    CCAResult
        The directions, with means of zero.

    Raises
    ------
    ValueError
        ``k`` exceeds ``min(p, q)``, or ``reg`` is negative.

    References
    ----------
    Hotelling, H. (1936). Relations between two sets of variates. Biometrika, 28(3-4),
    321-377.

    Examples
    --------
    >>> r = cca_from_covariance(np.eye(2), np.diag([0.2, 0.9]), np.eye(2))
    >>> r.correlations.round(6)
    array([0.9, 0.2])
    """
    xy = _validation.array(cxy, "cxy", ndim=2)
    p, q = xy.shape
    xx = _validation.array(cxx, "cxx", shape=(p, p))
    yy = _validation.array(cyy, "cyy", shape=(q, q))
    k = min(p, q) if k is None else k
    _validation.integer(k, "k", 1)
    if k > min(p, q):
        raise ValueError(f"k must be at most min(p, q) = {min(p, q)}")
    if reg < 0:
        raise ValueError("reg must not be negative")
    wx, wy = _inverse_root(xx, reg), _inverse_root(yy, reg)
    u, s, vt = np.linalg.svd(wx @ xy @ wy, full_matrices=False)
    return CCAResult(s[:k], wx @ u[:, :k], wy @ vt[:k].T, np.zeros(p), np.zeros(q))


def cca(x: FloatArray, y: FloatArray, k: int | None = None, reg: float = 0.0) -> CCAResult:
    """Canonical correlation analysis of paired samples.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, p)`` first set of variables, one row per item.
    y : numpy.ndarray
        ``(n, q)`` second set, for the same items.
    k : int, optional
        Number of directions, by default ``min(p, q)``.
    reg : float, default 0.0
        Added to the diagonals of both covariances. Without it, and with fewer items than
        variables, the correlations come out near 1 whatever the data.

    Returns
    -------
    CCAResult
        The correlations and the two projections.

    Raises
    ------
    ValueError
        ``x`` and ``y`` have different numbers of rows, or fewer than two.

    Examples
    --------
    The second set contains the first, rotated, so the correlations are 1.

    >>> x = np.random.default_rng(0).normal(size=(50, 2))
    >>> y = x @ np.array([[0.6, -0.8], [0.8, 0.6]])
    >>> cca(x, y).correlations.round(6)
    array([1., 1.])
    """
    a = _validation.array(x, "x", ndim=2)
    b = _validation.array(y, "y", ndim=2)
    n = len(a)
    if len(b) != n or n < 2:
        raise ValueError("x and y must have the same number of rows, at least 2")
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    a, b = a - ma, b - mb
    r = cca_from_covariance(a.T @ a / n, a.T @ b / n, b.T @ b / n, k, reg)
    return CCAResult(r.correlations, r.x_weights, r.y_weights, ma, mb)


def caption_counts(data: ImageText) -> FloatArray:
    """How often each caption uses each word.

    Parameters
    ----------
    data : ImageText
        The captioned images.

    Returns
    -------
    numpy.ndarray
        ``(n, len(CAPTION_WORDS))`` counts, special tokens included.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> caption_counts(image_text(3, seed=0)).shape
    (3, 22)
    """
    return np.asarray(
        (data.tokens[:, :, None] == np.arange(len(CAPTION_WORDS))).sum(axis=1), dtype=np.float64
    )


def cca_retrieval(result: CCAResult, x: FloatArray, y: FloatArray) -> float:
    """How often the nearest ``y`` in the shared space is the right one.

    Both sides are projected, each direction is weighted by its correlation, and
    similarity is the cosine.

    Parameters
    ----------
    result : CCAResult
        A fitted analysis.
    x : numpy.ndarray
        ``(m, p)`` queries.
    y : numpy.ndarray
        ``(m, q)`` candidates; row ``i`` answers query ``i``. A candidate identical to the
        right one counts as right.

    Returns
    -------
    float
        Fraction of the queries answered correctly.

    Examples
    --------
    >>> x = np.random.default_rng(0).normal(size=(50, 2))
    >>> cca_retrieval(cca(x, 2 * x), x, 2 * x)
    1.0
    """
    a = result.project_x(x) * result.correlations
    b = result.project_y(y) * result.correlations
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    best = np.argmax(a @ b.T, axis=1)
    return float(np.mean(np.all(np.isclose(y[best], y), axis=1)))
