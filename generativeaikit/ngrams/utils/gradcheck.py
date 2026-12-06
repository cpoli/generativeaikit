"""Central finite differences, to check hand-written gradients."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit.ngrams.core.base import FloatArray, IntArray

__all__ = ["numerical_gradient"]


def numerical_gradient(
    f: Callable[[], float],
    x: FloatArray,
    eps: float = 1e-6,
    max_entries: int | None = None,
    seed: int = 0,
) -> tuple[IntArray, FloatArray]:
    r"""Estimate :math:`\partial f / \partial x_i` by central differences.

    .. math::

       \frac{\partial f}{\partial x_i} \approx
       \frac{f(x + \epsilon e_i) - f(x - \epsilon e_i)}{2 \epsilon}

    ``x`` is perturbed in place (and restored), so ``f`` should read it.

    Parameters
    ----------
    f
        A function of no arguments that reads ``x``.
    x
        The float array to differentiate with respect to.
    eps
        The step.
    max_entries
        Check only this many randomly chosen entries (default all).
    seed
        Random seed for choosing entries.

    Returns
    -------
    tuple of numpy.ndarray
        The flat indices checked and the estimated partial derivatives.

    Examples
    --------
    >>> x = np.array([1.0, 2.0])
    >>> idx, g = numerical_gradient(lambda: float((x**2).sum()), x)
    >>> idx.tolist(), g.round(6).tolist()
    ([0, 1], [2.0, 4.0])
    """
    flat = x.reshape(-1)
    n = flat.size
    if max_entries is None or max_entries >= n:
        idx = np.arange(n)
    else:
        idx = np.sort(np.random.default_rng(seed).choice(n, max_entries, replace=False))
    grad = np.empty(len(idx))
    for j, i in enumerate(idx):
        old = flat[i]
        flat[i] = old + eps
        up = f()
        flat[i] = old - eps
        down = f()
        flat[i] = old
        grad[j] = (up - down) / (2 * eps)
    return idx.astype(np.int64), grad
