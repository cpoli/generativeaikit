"""A constructive picture of universal approximation (Cybenko 1989)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.neural.systems.history.base import Staircase

__all__ = ["staircase", "sup_error"]

Fn = Callable[[npt.NDArray[np.float64]], npt.ArrayLike]


def staircase(f: Fn, a: float, b: float, n_units: int, steepness: float | None = None) -> Staircase:
    """Approximate ``f`` on ``[a, b]`` by one hidden layer of ``n_units`` sigmoids.

    The grid ``x_k = a + k h`` with ``h = (b - a) / n_units`` is matched exactly: unit
    ``k`` switches on halfway between ``x_{k-1}`` and ``x_k`` with a step of
    ``f(x_k) - f(x_{k-1})``. For an ``L``-Lipschitz ``f`` the sup error is at most about
    ``L h``, so it falls like ``1 / n_units``.

    Parameters
    ----------
    f : callable
        Vectorized target function.
    a, b : float
        The interval, ``a < b``.
    n_units : int
    steepness : float, optional
        The hidden units' input weight; ``40 / h`` by default, steep enough that each
        unit is a step on the scale of the grid.

    Returns
    -------
    Staircase
        A callable network.

    References
    ----------
    G. Cybenko, "Approximation by superpositions of a sigmoidal function",
    *Mathematics of Control, Signals and Systems* 2(4), 303-314, 1989.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import staircase
    >>> net = staircase(np.sin, 0.0, np.pi, 50)
    >>> net.n_units, bool(np.isclose(net(np.pi / 2), 1.0, rtol=1e-6))
    (50, True)
    """
    _validation.integer(n_units, "n_units", minimum=1)
    if not a < b:
        raise ValueError("need a < b")
    h = (b - a) / n_units
    if steepness is None:
        steepness = 40.0 / h
    _validation.positive(steepness, "steepness")
    grid = np.linspace(a, b, n_units + 1)
    values = np.asarray(f(grid), dtype=np.float64)
    return Staircase(
        centers=0.5 * (grid[:-1] + grid[1:]),
        jumps=np.diff(values),
        base=float(values[0]),
        steepness=float(steepness),
    )


def sup_error(
    net: Callable[[npt.NDArray[np.float64]], npt.ArrayLike], f: Fn, x: np.ndarray
) -> float:
    """``max |net(x) - f(x)|`` over the sample points ``x``.

    Parameters
    ----------
    net : callable
        The approximation.
    f : callable
        The function it approximates.
    x : numpy.ndarray
        Points to compare them at, 1-D.

    Returns
    -------
    float
        Largest absolute difference over `x`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import sup_error
    >>> sup_error(np.sin, np.cos, np.array([0.0]))
    1.0
    """
    _validation.array(x, "x", ndim=1)
    diff = np.asarray(net(x), dtype=np.float64) - np.asarray(f(x), dtype=np.float64)
    return float(np.abs(diff).max())
