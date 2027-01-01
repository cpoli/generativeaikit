"""Small optimizers for the curve fits: Levenberg-Marquardt and golden-section search."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

__all__ = ["golden_section", "huber", "least_squares"]

FloatArray = npt.NDArray[np.float64]


def huber(r: npt.ArrayLike, delta: float) -> FloatArray:
    """Return the Huber loss of residuals ``r``: quadratic within ``delta``, linear beyond.

    Parameters
    ----------
    r : array_like
        Residuals, of any shape.
    delta : float
        Residual size at which the loss turns from quadratic to linear, positive.

    Returns
    -------
    numpy.ndarray
        Elementwise loss, the shape of ``r``.

    Examples
    --------
    >>> huber([0.5, 3.0], 1.0).tolist()
    [0.125, 2.5]
    """
    a = np.abs(np.asarray(r, dtype=np.float64))
    return np.asarray(np.where(a <= delta, 0.5 * a**2, delta * (a - 0.5 * delta)))


def least_squares(
    residual: Callable[[FloatArray], FloatArray],
    p0: npt.ArrayLike,
    *,
    delta: float | None = None,
    max_iter: int = 200,
    tol: float = 1e-12,
) -> tuple[FloatArray, float]:
    """Minimize ``sum(rho(residual(p)))`` by Levenberg-Marquardt.

    ``rho`` is the square (``delta=None``) or the Huber loss, handled by iteratively
    reweighted least squares: each step weights residuals beyond ``delta`` by
    ``delta / |r|``. The Jacobian is taken by central differences.

    Parameters
    ----------
    residual
        Maps a parameter vector to a residual vector.
    p0
        Starting parameters.
    delta
        Huber threshold, or ``None`` for plain least squares.
    max_iter
        Iteration limit.
    tol
        Stop when the objective improves by less than this, relatively.

    Returns
    -------
    tuple
        ``(p, objective)``: ``sum(r^2) / 2`` or ``sum(huber(r, delta))``.

    References
    ----------
    Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear
    parameters. *J. SIAM* 11(2), 431-441.

    Examples
    --------
    >>> x = np.arange(1.0, 6.0)
    >>> p, cost = least_squares(lambda p: p[0] * x + p[1] - (2 * x + 1), [0.0, 0.0])
    >>> np.allclose(p, [2.0, 1.0]), cost < 1e-12
    (True, True)
    """
    p = np.asarray(p0, dtype=np.float64).copy()

    def objective(q: FloatArray) -> float:
        r = residual(q)
        if not np.all(np.isfinite(r)):
            return np.inf
        return float(0.5 * r @ r if delta is None else huber(r, delta).sum())

    cost = objective(p)
    lam = 1e-3
    eye = np.eye(p.size)
    for _ in range(max_iter):
        r = residual(p)
        w = (
            np.ones_like(r)
            if delta is None
            else np.minimum(1.0, delta / np.maximum(np.abs(r), 1e-300))
        )
        J = np.empty((r.size, p.size))
        for j in range(p.size):
            h = 1e-6 * max(1.0, abs(p[j]))
            e = eye[j] * h
            J[:, j] = (residual(p + e) - residual(p - e)) / (2 * h)
        JW = J * w[:, None]
        g = JW.T @ r
        H = JW.T @ J
        improved = False
        for _ in range(30):
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
            new = objective(p + step)
            if new < cost:
                improved = True
                break
            lam *= 10.0
        if not improved:
            break
        rel = (cost - new) / max(cost, 1e-300)
        p, cost = p + step, new
        lam = max(lam / 10.0, 1e-12)
        if rel < tol:
            break
    return p, cost


def golden_section(f: Callable[[float], float], lo: float, hi: float, tol: float = 1e-10) -> float:
    """Return the minimizer of a unimodal ``f`` on ``[lo, hi]``.

    Parameters
    ----------
    f : callable
        Scalar function of a float, with a single minimum on the interval.
    lo, hi : float
        Ends of the interval, ``lo < hi``.
    tol : float
        Width at which to stop, relative to the size of the ends where that exceeds 1.

    Returns
    -------
    float
        Midpoint of the final interval.

    Raises
    ------
    ValueError
        If ``lo >= hi``.

    Examples
    --------
    >>> abs(golden_section(lambda x: (x - 2.0) ** 2, 0.0, 5.0) - 2.0) < 1e-6
    True
    """
    if not lo < hi:
        raise ValueError("need lo < hi")
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol * max(1.0, abs(a) + abs(b)):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = f(d)
    return float((a + b) / 2.0)
