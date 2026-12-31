"""Lloyd's k-means with k-means++ seeding, used to quantize feature vectors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:
    FloatArray = IntArray = np.ndarray

__all__ = ["kmeans"]


def _sq_distances(x: FloatArray, centers: FloatArray) -> FloatArray:
    d = (x**2).sum(1)[:, None] - 2 * x @ centers.T + (centers**2).sum(1)[None, :]
    return np.asarray(np.maximum(d, 0.0), dtype=np.float64)


def kmeans(x: FloatArray, k: int, seed: int, iterations: int = 50) -> tuple[FloatArray, IntArray]:
    """Cluster the rows of ``x`` into ``k`` groups.

    Seeding follows Arthur and Vassilvitskii, "k-means++: the advantages of careful
    seeding", SODA 2007; the updates are Lloyd's. An emptied cluster keeps its centre.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` points.
    k : int
        Number of clusters, at most ``n``.
    seed : int
        Seed of the k-means++ start.
    iterations : int, default 50
        Largest number of updates.

    Returns
    -------
    tuple of numpy.ndarray
        Centres, shape ``(k, d)``, and the label of each row.

    Examples
    --------
    >>> x = np.array([[0.0], [0.1], [5.0], [5.1]])
    >>> centers, labels = kmeans(x, 2, seed=0)
    >>> sorted(centers.ravel().round(2).tolist())
    [0.05, 5.05]
    """
    v.array(x, "x", ndim=2, kind="f")
    v.integer(k, "k", 1)
    v.seed(seed)
    v.integer(iterations, "iterations", 1)
    if k > len(x):
        raise ValueError("k must not exceed the number of rows")
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = _sq_distances(x, np.array(centers)).min(1)
        total = d.sum()
        probs = d / total if total > 0 else np.full(len(x), 1.0 / len(x))
        centers.append(x[rng.choice(len(x), p=probs)])
    c = np.array(centers, dtype=np.float64)
    labels = np.zeros(len(x), dtype=np.int64)
    for step in range(iterations):
        new = _sq_distances(x, c).argmin(1).astype(np.int64)
        if step > 0 and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            members = x[labels == j]
            if len(members):
                c[j] = members.mean(0)
    return c, labels
