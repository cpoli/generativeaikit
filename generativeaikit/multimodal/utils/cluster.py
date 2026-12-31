"""Seeded k-means (Lloyd's algorithm with k-means++ seeding)."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.multimodal.core.base import FloatArray, IntArray


def kmeans(x: FloatArray, k: int, steps: int = 20, seed: int = 0) -> tuple[FloatArray, IntArray]:
    """Cluster points with Lloyd's algorithm, started from k-means++ centres.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` points.
    k : int
        Number of clusters, at most ``n``.
    steps : int, default 20
        Lloyd iterations; there is no early stop.
    seed : int, default 0
        Seed of the starting centres.

    Returns
    -------
    centres : numpy.ndarray
        ``(k, d)`` cluster centres.
    labels : numpy.ndarray
        ``(n,)`` index of the centre nearest to each point.

    Raises
    ------
    ValueError
        ``k`` exceeds the number of points.

    Examples
    --------
    >>> import numpy as np
    >>> c, lab = kmeans(np.array([[0.0], [0.1], [5.0], [5.1]]), 2)
    >>> sorted(np.round(c[:, 0], 2).tolist()), int(lab[0] == lab[1])
    ([0.05, 5.05], 1)
    """
    pts = _validation.array(x, "x", ndim=2, kind="fiu").astype(np.float64)
    _validation.integer(k, "k", 1)
    if k > len(pts):
        raise ValueError(f"k={k} exceeds the {len(pts)} points")
    rng = np.random.default_rng(seed)
    centres = [pts[rng.integers(len(pts))]]
    for _ in range(1, k):
        d2 = np.min(((pts[:, None] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(pts), 1 / len(pts))
        centres.append(pts[rng.choice(len(pts), p=p)])
    c = np.array(centres)
    for _ in range(steps):
        labels = np.argmin(((pts[:, None] - c[None]) ** 2).sum(-1), axis=1)
        for j in range(k):
            if np.any(labels == j):
                c[j] = pts[labels == j].mean(axis=0)
    labels = np.argmin(((pts[:, None] - c[None]) ** 2).sum(-1), axis=1)
    return c, labels.astype(np.int64)
