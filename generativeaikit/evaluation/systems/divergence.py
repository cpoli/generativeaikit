"""Distribution-level comparisons on quantized features: PRD and MAUVE.

Both cluster the pooled features with k-means and compare the two cluster
histograms. As in :mod:`~generativeaikit.evaluation.systems.generative`, the features come
from a random projection that stands in for Inception (or GPT-2) embeddings.

M. S. M. Sajjadi, O. Bachem, M. Lucic, O. Bousquet and S. Gelly, "Assessing
generative models via precision and recall", *NeurIPS* (2018).
K. Pillutla et al., "MAUVE: measuring the gap between neural text and human text
using divergence frontiers", *NeurIPS* (2021).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import Histograms, MauveResult, PRDCurve
from generativeaikit.evaluation.utils.clustering import kmeans

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray

__all__ = ["kl_divergence", "mauve", "prd_curve", "prd_scores", "quantize"]


def quantize(
    features_p: FloatArray, features_q: FloatArray, clusters: int, seed: int
) -> Histograms:
    """Cluster the pooled features and return each set's cluster frequencies.

    Parameters
    ----------
    features_p : numpy.ndarray
        ``(n, d)`` features of the reference set.
    features_q : numpy.ndarray
        ``(m, d)`` features of the model set.
    clusters : int
        Number of k-means clusters.
    seed : int
        Seed of the random generator.

    Returns
    -------
    Histograms
        Both histograms, ``(clusters,)``, and the cluster centres, ``(clusters, d)``.
    """
    v.array(features_p, "features_p", ndim=2, kind="f")
    v.array(features_q, "features_q", ndim=2, kind="f")
    centers, labels = kmeans(np.vstack([features_p, features_q]), clusters, seed)
    n = len(features_p)
    p = np.bincount(labels[:n], minlength=clusters) / n
    q = np.bincount(labels[n:], minlength=clusters) / len(features_q)
    return Histograms(p.astype(np.float64), q.astype(np.float64), centers)


def _check_hist(p: FloatArray, q: FloatArray) -> None:
    for name, h in (("p", p), ("q", q)):
        v.array(h, name, ndim=1, kind="f")
        if (h < 0).any() or abs(h.sum() - 1) > 1e-9:
            raise ValueError(f"{name} must be a probability vector")
    if p.shape != q.shape:
        raise ValueError("p and q need the same length")


def prd_curve(p: FloatArray, q: FloatArray, n_angles: int = 1001) -> PRDCurve:
    """Precision :math:`\\alpha(\\lambda) = \\sum_\\omega \\min(\\lambda P, Q)` and recall
    :math:`\\beta(\\lambda) = \\alpha(\\lambda)/\\lambda`, on :math:`\\lambda = \\tan\\theta`.

    ``p`` is the reference and ``q`` the model. Angles span the open interval
    :math:`(0, \\pi/2)`, and an odd ``n_angles`` puts :math:`\\theta = \\pi/4` on the grid.

    Parameters
    ----------
    p : numpy.ndarray
        ``(clusters,)`` histogram of the reference (human) set, summing to 1.
    q : numpy.ndarray
        ``(clusters,)`` histogram of the model set, summing to 1.
    n_angles : int, default 1001
        Number of points on the curve.

    Returns
    -------
    PRDCurve
        Precision, recall and slope, each ``(n_angles,)``.

    Examples
    --------
    >>> c = prd_curve(np.array([0.5, 0.5]), np.array([0.5, 0.5]), 3)
    >>> round(c.f_beta(1.0), 12)
    1.0
    """
    _check_hist(p, q)
    v.integer(n_angles, "n_angles", 1)
    theta = np.linspace(0, np.pi / 2, n_angles + 2)[1:-1]
    lam = np.tan(theta)
    alpha = np.minimum(lam[:, None] * p[None, :], q[None, :]).sum(1)
    return PRDCurve(np.minimum(alpha, 1.0), np.minimum(alpha / lam, 1.0), lam)


def prd_scores(
    features_p: FloatArray,
    features_q: FloatArray,
    clusters: int = 20,
    runs: int = 5,
    seed: int = 0,
    n_angles: int = 1001,
) -> PRDCurve:
    """Average :func:`prd_curve` over ``runs`` independent k-means quantizations.

    Parameters
    ----------
    features_p : numpy.ndarray
        ``(n, d)`` features of the reference set.
    features_q : numpy.ndarray
        ``(m, d)`` features of the model set.
    clusters : int, default 20
        Number of k-means clusters.
    runs : int, default 5
        Number of quantizations to average.
    seed : int, default 0
        Seed of the first run; run ``r`` uses ``seed + r``.
    n_angles : int, default 1001
        Number of points on the curve.

    Returns
    -------
    PRDCurve
        The averaged curve.
    """
    v.integer(runs, "runs", 1)
    curves = [
        prd_curve(*_pq(quantize(features_p, features_q, clusters, seed + r)), n_angles)
        for r in range(runs)
    ]
    return PRDCurve(
        np.mean([c.precision for c in curves], 0),
        np.mean([c.recall for c in curves], 0),
        curves[0].lambdas,
    )


def _pq(h: Histograms) -> tuple[FloatArray, FloatArray]:
    return h.p, h.q


def kl_divergence(p: FloatArray, q: FloatArray) -> float:
    """:math:`\\sum p \\log(p/q)`, with :math:`0 \\log 0 = 0` and ``inf`` if ``q`` misses mass.

    Parameters
    ----------
    p : numpy.ndarray
        ``(k,)`` probabilities.
    q : numpy.ndarray
        ``(k,)`` probabilities.

    Returns
    -------
    float
        The divergence in nats.

    Examples
    --------
    >>> kl_divergence(np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    0.0
    """
    mask = p > 0
    if (q[mask] == 0).any():
        return float("inf")
    return float((p[mask] * np.log(p[mask] / q[mask])).sum())


def mauve(p: FloatArray, q: FloatArray, scaling: float = 5.0, n_points: int = 101) -> MauveResult:
    """Area under the divergence frontier of ``p`` (human) and ``q`` (model).

    For :math:`R_\\lambda = \\lambda P + (1-\\lambda) Q` the frontier is the curve
    :math:`(e^{-c\\,\\mathrm{KL}(Q\\|R_\\lambda)}, e^{-c\\,\\mathrm{KL}(P\\|R_\\lambda)})`,
    closed with the points :math:`(0, 1)` and :math:`(1, 0)`. Equal histograms give
    exactly 1.

    Parameters
    ----------
    p : numpy.ndarray
        ``(clusters,)`` histogram of the reference (human) set, summing to 1.
    q : numpy.ndarray
        ``(clusters,)`` histogram of the model set, summing to 1.
    scaling : float, default 5.0
        The constant ``c`` that multiplies each divergence.
    n_points : int, default 101
        Number of mixture weights strictly between 0 and 1.

    Returns
    -------
    MauveResult
        The area and the ``n_points + 2`` points of the frontier.

    Examples
    --------
    >>> round(mauve(np.array([0.3, 0.7]), np.array([0.3, 0.7])).score, 12)
    1.0
    """
    _check_hist(p, q)
    v.positive(scaling, "scaling")
    v.integer(n_points, "n_points", 1)
    lam = np.linspace(0, 1, n_points + 2)[1:-1]
    xs = [0.0, 1.0]
    ys = [1.0, 0.0]
    for t in lam:
        r = t * p + (1 - t) * q
        xs.append(float(np.exp(-scaling * kl_divergence(q, r))))
        ys.append(float(np.exp(-scaling * kl_divergence(p, r))))
    x, y = np.array(xs), np.array(ys)
    order = np.lexsort((-y, x))
    x, y = x[order], y[order]
    area = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))
    return MauveResult(area, x, y, float(scaling))
