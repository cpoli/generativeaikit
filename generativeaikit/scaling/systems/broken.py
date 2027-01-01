"""Broken neural scaling laws: power laws joined by smooth breaks.

A single power law cannot follow a curve that speeds up, stalls or turns back. Caballero et
al. (2022) multiply power laws that switch on at ``d_i`` over a width ``f_i``. The exponent
then changes from one stretch to the next, and may change sign, which covers double descent
and sudden improvements with the same formula.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import BrokenPowerLaw, FloatArray
from generativeaikit.scaling.systems.fitting import _pair, _rmse
from generativeaikit.scaling.utils.optimize import least_squares

__all__ = ["fit_broken_power_law"]


def fit_broken_power_law(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    breaks: int = 1,
    limit: float = 0.0,
    starts: int = 40,
    seed: int = 0,
) -> BrokenPowerLaw:
    """Fit a broken power law by least squares on ``log y`` from random starts.

    Parameters
    ----------
    x : array_like
        ``(R,)`` positive amounts of the resource: data, parameters or training time.
    y : array_like
        ``(R,)`` positive metric values, at least ``3 breaks + 2`` of them.
    breaks : int
        Number of breaks ``K``; 0 fits a plain power law.
    limit : float
        The constant ``a`` the power laws are added to, below every ``y``.
    starts : int
        Random starting points; the best fit is kept.
    seed : int
        Seed of the starting points.

    Returns
    -------
    BrokenPowerLaw
        The fitted law, with its breaks in increasing order.

    References
    ----------
    Caballero, E., Gupta, K., Rish, I. and Krueger, D. (2023). Broken neural scaling laws.
    *ICLR*.

    Examples
    --------
    >>> x = np.geomspace(1, 1e4, 30)
    >>> fit = fit_broken_power_law(x, 1 / (1 + (x / 100) ** 2), starts=10)
    >>> (round(float(fit.d[0])), np.abs(fit.exponents).round(3).tolist())
    (100, [0.0, 2.0])
    """
    integer(breaks, "breaks", minimum=0)
    integer(starts, "starts", minimum=1)
    check_seed(seed)
    X, Y = _pair(x, y, 3 * breaks + 2)
    if not 0 <= limit < np.min(Y):
        raise ValueError("limit must be non-negative and below every y")
    lx, ly = np.log(X), np.log(Y)
    low, high = np.min(lx), np.max(lx)

    def law(p: FloatArray) -> BrokenPowerLaw:
        c, d, f = np.clip(p[2:], -50, 50).reshape(breaks, 3).T
        order = np.argsort(d)
        return BrokenPowerLaw(
            a=float(limit),
            b=float(np.exp(np.clip(p[0], -50, 50))),
            c0=float(np.clip(p[1], -50, 50)),
            c=c[order],
            d=np.exp(np.clip(d, low, high))[order],
            f=np.exp(np.clip(f, -5, 3))[order],
            rmse=0.0,
        )

    def residual(p: FloatArray) -> FloatArray:
        return np.asarray(np.log(np.maximum(law(p).predict(X), 1e-300)) - ly)

    rng = np.random.default_rng(seed)
    best, cost = np.zeros(2 + 3 * breaks), np.inf
    for _ in range(starts):
        middle = np.sort(rng.uniform(low, high, breaks))
        shape = np.stack([2 * rng.normal(size=breaks), middle, rng.uniform(-3, 0, breaks)], axis=1)
        p0 = np.concatenate([[ly[np.argmin(lx)], rng.normal()], shape.ravel()])
        p, value = least_squares(residual, p0, max_iter=100)
        if value < cost:
            best, cost = p, value
    fit = law(best)
    return BrokenPowerLaw(fit.a, fit.b, fit.c0, fit.c, fit.d, fit.f, _rmse(residual(best)))
