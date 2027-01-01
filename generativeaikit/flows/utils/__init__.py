"""Helpers for :mod:`generativeaikit.flows`: normal CDFs, brute-force Jacobians, assignment and
sample distances.

Everything here is plain NumPy and serves as the independent check in the tests: the
brute-force log-determinant differentiates a flow by central differences, and the
assignment solver is compared with an enumeration of permutations.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

__all__ = [
    "binary_codes",
    "brute_force_jacobian",
    "brute_force_log_det",
    "grid_log_partition",
    "linear_assignment",
    "normal_cdf",
    "normal_ppf",
    "sliced_wasserstein",
]

Array = npt.NDArray[np.float64]

_erf = np.frompyfunc(math.erf, 1, 1)


def normal_cdf(x: npt.ArrayLike) -> Array:
    """The standard normal CDF ``Phi(x)``, through :func:`math.erf`.

    Parameters
    ----------
    x : array_like
        Points, of any shape.

    Returns
    -------
    numpy.ndarray
        Probabilities, of the same shape.

    Examples
    --------
    >>> float(normal_cdf(0.0))
    0.5
    """
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.asarray(_erf(x / math.sqrt(2.0)), dtype=np.float64))


def normal_ppf(u: npt.ArrayLike) -> Array:
    """The standard normal quantile ``Phi^{-1}(u)`` for ``0 < u < 1``.

    Acklam's rational approximation (relative error about ``1e-9``) followed by two
    Newton steps on :func:`normal_cdf`, which bring it to rounding error.

    Parameters
    ----------
    u : array_like
        Probabilities strictly between 0 and 1, of any shape.

    Returns
    -------
    numpy.ndarray
        Quantiles, of the same shape.

    Examples
    --------
    >>> round(float(normal_ppf(0.975)), 6)
    1.959964
    """
    u = np.asarray(u, dtype=np.float64)
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.3577518672690, -30.66479806614716, 2.506628277459239)  # fmt: skip
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572)  # fmt: skip
    c = (-7.784894002430293e-03, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)  # fmt: skip
    d = (7.784695709041462e-03, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
    low = np.minimum(u, 1 - u)
    tail = low < 0.02425
    q = np.sqrt(-2 * np.log(np.where(tail, low, 0.5)))
    x_tail = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
    )
    x_tail = np.where(u < 0.5, x_tail, -x_tail)
    r = (u - 0.5) ** 2
    x_mid = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * (u - 0.5)) / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
    )
    x = np.where(tail, x_tail, x_mid)
    for _ in range(2):
        x = x - (normal_cdf(x) - u) * math.sqrt(2 * math.pi) * np.exp(0.5 * x * x)
    return np.asarray(x)


def brute_force_jacobian(
    fn: Callable[[Array], Array], x: npt.ArrayLike, eps: float = 1e-5
) -> Array:
    """The Jacobian ``J[k, i, j] = d fn(x)_i / d x_j`` at each row, by central differences.

    Parameters
    ----------
    fn : callable
        Maps an ``(n, d)`` array to an ``(n, d)`` array, row by row.
    x : array_like
        ``(n, d)`` points.
    eps : float
        Half-width of the central difference.

    Returns
    -------
    numpy.ndarray
        ``(n, d, d)`` Jacobians, with an error of order ``eps**2``.

    Examples
    --------
    >>> J = brute_force_jacobian(lambda x: 2 * x, np.ones((1, 2)))
    >>> bool(np.allclose(J[0], 2 * np.eye(2)))
    True
    """
    x = np.asarray(x, dtype=np.float64)
    n, d = x.shape
    J = np.empty((n, d, d))
    for j in range(d):
        step = np.zeros(d)
        step[j] = eps
        J[:, :, j] = (np.asarray(fn(x + step)) - np.asarray(fn(x - step))) / (2 * eps)
    return J


def brute_force_log_det(fn: Callable[[Array], Array], x: npt.ArrayLike, eps: float = 1e-5) -> Array:
    """``log |det J|`` of :func:`brute_force_jacobian`, by :func:`numpy.linalg.slogdet`.

    Parameters
    ----------
    fn : callable
        Maps an ``(n, d)`` array to an ``(n, d)`` array, row by row.
    x : array_like
        ``(n, d)`` points.
    eps : float
        Half-width of the central difference.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log-determinants, in nats.

    Examples
    --------
    >>> brute_force_log_det(lambda x: 3 * x, np.ones((2, 2))).round(6).tolist()
    [2.197225, 2.197225]
    """
    return np.asarray(np.linalg.slogdet(brute_force_jacobian(fn, x, eps))[1])


def linear_assignment(cost: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """The permutation ``p`` minimizing ``sum_i cost[i, p[i]]`` for a square cost.

    The Hungarian method in its shortest-augmenting-path form (Kuhn 1955,
    Jonker and Volgenant 1987), ``O(n^3)``. Minibatch optimal transport uses it to pair
    noise with data.

    Parameters
    ----------
    cost : array_like
        ``(n, n)`` matrix; ``cost[i, j]`` is the cost of giving column ``j`` to row ``i``.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` column indices, one per row.

    Raises
    ------
    ValueError
        A cost matrix that is not square.

    Examples
    --------
    >>> linear_assignment([[4.0, 1.0], [2.0, 8.0]]).tolist()
    [1, 0]
    """
    C = np.asarray(cost, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"cost must be a square matrix, not shape {C.shape}")
    n = C.shape[0]
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    match = np.zeros(n + 1, dtype=np.int64)  # match[j] = row assigned to column j (1-based)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = match[j0]
            cur = C[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[match[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    perm = np.empty(n, dtype=np.int64)
    perm[match[1:] - 1] = np.arange(n)
    return perm


def sliced_wasserstein(
    a: npt.ArrayLike, b: npt.ArrayLike, projections: int = 64, seed: int = 0
) -> float:
    """The sliced 2-Wasserstein distance between two equal-size samples.

    The root mean, over random unit directions, of the squared 1D Wasserstein-2
    distance between the projected samples (sorted and matched).

    Parameters
    ----------
    a, b : array_like
        ``(n, d)`` samples of the same shape.
    projections : int
        Number of random directions.
    seed : int
        Seed of the directions.

    Returns
    -------
    float
        The distance, in the units of the samples.

    Raises
    ------
    ValueError
        Samples of different shapes.

    Examples
    --------
    >>> x = np.random.default_rng(0).normal(size=(100, 2))
    >>> sliced_wasserstein(x, x)
    0.0
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"samples must have one shape, not {a.shape} and {b.shape}")
    dirs = np.random.default_rng(seed).normal(size=(projections, a.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pa, pb = np.sort(a @ dirs.T, axis=0), np.sort(b @ dirs.T, axis=0)
    return float(np.sqrt(((pa - pb) ** 2).mean()))


def binary_codes(points: npt.ArrayLike, bits: int = 4, lim: float = 4.0) -> npt.NDArray[np.int64]:
    """Quantize 2D points to a ``2 bits``-bit binary code: ``bits`` per coordinate.

    Each coordinate is clipped to ``[-lim, lim)``, cut into ``2**bits`` equal cells
    and written most significant bit first, so the codes of one point enumerate the
    cells of a ``2**bits`` by ``2**bits`` grid.

    Parameters
    ----------
    points : array_like
        ``(n, 2)`` points.
    bits : int
        Bits per coordinate.
    lim : float
        Half-width of the square that the grid covers.

    Returns
    -------
    numpy.ndarray
        ``(n, 2 * bits)`` zeros and ones, the first coordinate's bits first.

    Examples
    --------
    >>> binary_codes([[-4.0, 3.99]], bits=2).tolist()
    [[0, 0, 1, 1]]
    """
    p = np.asarray(points, dtype=np.float64)
    cells = 2**bits
    idx = np.clip(((p + lim) / (2 * lim) * cells).astype(np.int64), 0, cells - 1)
    shifts = np.arange(bits - 1, -1, -1)
    out = (idx[:, :, None] >> shifts) & 1
    return np.asarray(out.reshape(len(p), -1), dtype=np.int64)


def grid_log_partition(energy: Callable[[Array], Array], lim: float = 4.0, n: int = 400) -> float:
    """``log Z = log int exp(-energy(x)) dx`` over ``[-lim, lim]^2`` by a midpoint rule.

    Parameters
    ----------
    energy : callable
        Maps ``(m, 2)`` points to ``(m,)`` energies, in units of ``kT``.
    lim : float
        Half-width of the integration square.
    n : int
        Grid cells per side.

    Returns
    -------
    float
        ``log Z``, in nats.

    Examples
    --------
    >>> round(grid_log_partition(lambda x: 0.5 * (x**2).sum(axis=1), lim=7.0), 6)  # log 2 pi
    1.837877
    """
    h = 2 * lim / n
    g = -lim + h * (np.arange(n) + 0.5)
    X, Y = np.meshgrid(g, g)
    e = -np.asarray(energy(np.stack([X.ravel(), Y.ravel()], axis=1)))
    m = float(np.max(e))
    return m + float(np.log(np.exp(e - m).sum() * h * h))
