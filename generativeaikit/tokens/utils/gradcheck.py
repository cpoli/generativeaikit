"""Central finite differences for the hand-written embedding gradients.

The brief for this domain forbids the engine, so ``neural.gradcheck`` is not
available; this is the same check, for plain NumPy arrays.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = np.ndarray


__all__ = ["numerical_gradient"]


def numerical_gradient(f: Callable[[], float], x: FloatArray, eps: float = 1e-6) -> FloatArray:
    """Estimate ``d f / d x`` by central differences, perturbing ``x`` in place.

    Parameters
    ----------
    f
        A function of no arguments that reads ``x`` (and anything else) and
        returns a scalar loss.
    x
        The float array to differentiate with respect to; restored afterwards.
    eps
        Step size.

    Returns
    -------
    numpy.ndarray
        Array shaped like ``x``.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([1.0, 2.0])
    >>> np.allclose(numerical_gradient(lambda: float(x @ x), x), 2 * x)
    True
    """
    grad = np.zeros_like(x)
    flat, g = x.reshape(-1), grad.reshape(-1)
    for i in range(flat.size):
        old = flat[i]
        flat[i] = old + eps
        up = f()
        flat[i] = old - eps
        down = f()
        flat[i] = old
        g[i] = (up - down) / (2 * eps)
    return grad
