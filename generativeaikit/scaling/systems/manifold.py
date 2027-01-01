"""Scaling exponents from the data manifold's dimension (Sharma and Kaplan 2020).

A model that resolves a ``d``-dimensional data manifold into ``N`` pieces gives each one a
side of about ``N^(-1/d)``. A piecewise-linear model misses a smooth target by the square
of that side, so its squared error falls as ``N^(-4/d)``: the lower the intrinsic
dimension, the steeper the scaling law. The intrinsic dimension itself can be measured
from nearest-neighbour distances alone (Facco et al. 2017).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import FloatArray, ManifoldScaling
from generativeaikit.scaling.systems.fitting import fit_power_law

__all__ = ["manifold_data", "piecewise_linear_scaling", "two_nn_dimension"]


def manifold_data(
    n: int, dimension: int, *, ambient: int = 16, seed: int = 0
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Sample a smooth target on a ``dimension``-dimensional manifold in ``ambient`` space.

    The intrinsic coordinates ``z`` are uniform on ``[0, 1]^d``. The embedding is
    ``x = tanh(z M)`` for a random ``d x ambient`` matrix ``M``, a curved but smooth
    sheet, and the target is ``y = sum_i sin(2 z_i)``.

    Parameters
    ----------
    n : int
        Number of points.
    dimension : int
        Intrinsic dimension ``d`` of the manifold.
    ambient : int
        Dimension of the space it is embedded in, at least ``dimension``.
    seed : int
        Seed of the coordinates and of ``M``.

    Returns
    -------
    tuple
        ``(z, x, y)`` of shapes ``(n, d)``, ``(n, ambient)`` and ``(n,)``.

    Examples
    --------
    >>> z, x, y = manifold_data(5, 2)
    >>> z.shape, x.shape, y.shape
    ((5, 2), (5, 16), (5,))
    """
    integer(n, "n", minimum=1)
    integer(dimension, "dimension", minimum=1)
    integer(ambient, "ambient", minimum=dimension)
    check_seed(seed)
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(dimension, ambient))
    z = rng.uniform(size=(n, dimension))
    return z, np.tanh(z @ M), np.sin(2.0 * z).sum(axis=1)


def two_nn_dimension(x: npt.ArrayLike) -> float:
    """Estimate intrinsic dimension from the ratio of second to first neighbour distances.

    For locally uniform data the ratio ``mu = r2 / r1`` follows ``P(mu > m) = m^(-d)``, so
    the maximum-likelihood dimension is ``n / sum(log mu)``.

    Parameters
    ----------
    x
        ``(n, ambient)`` points, ``n >= 3``, no duplicates.

    Returns
    -------
    float
        The estimate of ``d``.

    References
    ----------
    Facco, E., d'Errico, M., Rodriguez, A. and Laio, A. (2017). Estimating the intrinsic
    dimension of datasets by a minimal neighborhood information. *Sci. Rep.* 7, 12140.

    Examples
    --------
    >>> pts = np.random.default_rng(0).uniform(size=(2000, 3))
    >>> abs(two_nn_dimension(pts) - 3) < 0.3
    True
    """
    pts = np.asarray(x, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        raise ValueError("x must be (n, ambient) with n >= 3")
    sq = (pts**2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * pts @ pts.T, 0.0)
    np.fill_diagonal(d2, np.inf)
    two = np.sqrt(np.partition(d2, 1, axis=1)[:, :2])
    if np.any(two[:, 0] <= 0):
        raise ValueError("x has duplicate points")
    return float(pts.shape[0] / np.log(two[:, 1] / two[:, 0]).sum())


def piecewise_linear_scaling(
    dimension: int,
    cells: npt.ArrayLike,
    *,
    n_train: int = 20000,
    n_test: int = 2000,
    seed: int = 0,
) -> ManifoldScaling:
    """Test error of a Voronoi piecewise-linear model against its parameter count.

    The model places ``K`` centres at random training points, assigns every point to its
    nearest centre, and fits an affine function of ``z`` in each cell: ``K (d + 1)``
    parameters. Sharma and Kaplan's argument predicts the squared error falls as
    ``N^(-4/d)``.

    Parameters
    ----------
    dimension
        Intrinsic dimension ``d`` of :func:`manifold_data`.
    cells
        Cell counts ``K``.
    n_train, n_test
        Training and test points.
    seed
        Seed of the data and centres.

    Returns
    -------
    ManifoldScaling
        With a pure power law fitted through the points.

    References
    ----------
    Sharma, U. and Kaplan, J. (2020). A neural scaling law from the dimension of the data
    manifold. arXiv:2004.10802. Published as *JMLR* 23(9), 2022.

    Examples
    --------
    >>> s = piecewise_linear_scaling(2, [16, 64, 256], n_train=8000, n_test=1000)
    >>> abs(s.fit.alpha - 2.0) < 0.4
    True
    """
    integer(dimension, "dimension", minimum=1)
    integer(n_train, "n_train", minimum=2)
    integer(n_test, "n_test", minimum=1)
    K = np.asarray(cells, dtype=np.int64).ravel()
    if K.size < 2 or np.any(K < 1) or np.any(n_train < K):
        raise ValueError("need at least two cell counts in [1, n_train]")
    z, _, y = manifold_data(n_train + n_test, dimension, seed=seed)
    zt, yt = z[n_train:], y[n_train:]
    z, y = z[:n_train], y[:n_train]
    rng = np.random.default_rng(seed + 1)
    d = dimension
    losses = []
    for k in K:
        centres = z[rng.choice(n_train, size=k, replace=False)]
        cell = _nearest(z, centres)
        cell_t = _nearest(zt, centres)
        F = np.hstack([np.ones((n_train, 1)), z])
        # per-cell normal equations, with a small ridge so sparse cells stay solvable
        G = np.zeros((k, d + 1, d + 1))
        b = np.zeros((k, d + 1))
        np.add.at(G, cell, F[:, :, None] * F[:, None, :])
        np.add.at(b, cell, F * y[:, None])
        coef = np.linalg.solve(G + 1e-8 * np.eye(d + 1), b[:, :, None])[:, :, 0]
        Ft = np.hstack([np.ones((n_test, 1)), zt])
        pred = np.einsum("ij,ij->i", Ft, coef[cell_t])
        losses.append(float(np.mean((pred - yt) ** 2)))
    params = (K * (d + 1)).astype(np.float64)
    loss = np.array(losses)
    return ManifoldScaling(params, loss, d, fit_power_law(params, loss, irreducible=False))


def _nearest(points: FloatArray, centres: FloatArray) -> npt.NDArray[np.int64]:
    d2 = (points**2).sum(1)[:, None] - 2.0 * points @ centres.T + (centres**2).sum(1)[None, :]
    return np.asarray(np.argmin(d2, axis=1), dtype=np.int64)
