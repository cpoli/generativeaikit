"""Unnormalized 2D target densities ``p(x) = exp(-u(x)) / Z`` for variational flows.

Rezende and Mohamed's (2015) ring-shaped ``U1`` tests whether a flow can wrap a Gaussian
into a ring, and the tilted double well is the toy Boltzmann distribution of Noé et
al. (2019). The statistical mechanics behind ``exp(-u / kT)`` belongs to physicskit's
``statphys`` package; here ``kT = 1``.
"""

from __future__ import annotations

import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.flows.core.base import as_tensor

__all__ = ["DOUBLE_WELL", "double_well_energy", "ring_energy"]

DOUBLE_WELL = {"a": 1.0, "b": 4.0, "c": 0.5, "d": 1.0}
"""The default double-well coefficients, with minima near ``x_1 = -2`` (deeper) and ``x_1 = 2``."""


def ring_energy(x: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
    """Rezende and Mohamed's ``U1``: a ring of radius 2 cut by two Gaussian bumps.

    ``u(x) = ((|x| - 2) / 0.4)^2 / 2 - log(exp(-((x_1 - 2) / 0.6)^2 / 2) +
    exp(-((x_1 + 2) / 0.6)^2 / 2))``.

    Parameters
    ----------
    x : array_like or Tensor
        ``(n, 2)`` points.

    Returns
    -------
    Tensor
        ``(n,)`` energies, in units of ``kT``.

    Examples
    --------
    >>> round(float(ring_energy([[2.0, 0.0]]).data[0]), 4)
    -0.0
    """
    x = as_tensor(x)
    r = ((x * x).sum(axis=1) + 1e-12) ** 0.5
    x1 = nn.getitem(x, (slice(None), 0))
    bumps = nn.stack([((x1 - 2.0) / 0.6) ** 2 * -0.5, ((x1 + 2.0) / 0.6) ** 2 * -0.5], axis=1)
    return ((r - 2.0) / 0.4) ** 2 * 0.5 - nn.logsumexp(bumps, axis=1)


def double_well_energy(
    x: nn.Tensor | npt.ArrayLike,
    a: float = DOUBLE_WELL["a"],
    b: float = DOUBLE_WELL["b"],
    c: float = DOUBLE_WELL["c"],
    d: float = DOUBLE_WELL["d"],
) -> nn.Tensor:
    """The tilted double well ``u(x) = a x_1^4 / 4 - b x_1^2 / 2 + c x_1 + d x_2^2 / 2``.

    Noé, Olsson, Köhler and Wu (2019), section "Double well". The energy is
    separable, so its partition functions are 1D integrals (see
    :func:`double_well_free_energy`).

    Parameters
    ----------
    x : array_like or Tensor
        ``(n, 2)`` configurations.
    a, b : float
        Quartic and quadratic coefficients along ``x_1``; without tilt the minima are at
        ``x_1 = +-sqrt(b / a)``.
    c : float
        Tilt; a positive value makes the left well the deeper one.
    d : float
        Stiffness along ``x_2``, whose variance is ``1 / d``.

    Returns
    -------
    Tensor
        ``(n,)`` energies, in units of ``kT``.

    Examples
    --------
    >>> double_well_energy([[0.0, 0.0], [-2.0, 0.0]]).data.tolist()
    [0.0, -5.0]
    """
    x = as_tensor(x)
    x1 = nn.getitem(x, (slice(None), 0))
    x2 = nn.getitem(x, (slice(None), 1))
    return (x1**4) * (0.25 * a) - (x1 * x1) * (0.5 * b) + x1 * c + (x2 * x2) * (0.5 * d)
