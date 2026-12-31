"""Stable softmax, sigmoid and a central-difference gradient for checking hand-written ones."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray

__all__ = ["central_difference", "log_softmax", "logsumexp", "sigmoid", "softmax"]


def logsumexp(x: FloatArray, axis: int = -1) -> FloatArray:
    """:math:`\\log \\sum_k e^{x_k}` along ``axis``, shifted by the maximum for stability.

    Parameters
    ----------
    x : numpy.ndarray
        Input of any shape.
    axis : int, default -1
        Axis to sum over.

    Returns
    -------
    numpy.ndarray
        The result, without that axis.

    Examples
    --------
    >>> float(logsumexp(np.array([0.0, 0.0])))  # doctest: +ELLIPSIS
    0.693...
    """
    m = np.max(x, axis=axis, keepdims=True)
    out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return np.asarray(np.squeeze(out, axis=axis), dtype=np.float64)


def log_softmax(x: FloatArray, axis: int = -1) -> FloatArray:
    """:math:`x_k - \\log \\sum_j e^{x_j}` along ``axis``.

    Parameters
    ----------
    x : numpy.ndarray
        Input of any shape.
    axis : int, default -1
        Axis to normalise over.

    Returns
    -------
    numpy.ndarray
        Log-probabilities, the shape of ``x``.
    """
    return np.asarray(x - np.expand_dims(logsumexp(x, axis), axis), dtype=np.float64)


def softmax(x: FloatArray, axis: int = -1) -> FloatArray:
    """Softmax along ``axis``; rows sum to 1.

    Parameters
    ----------
    x : numpy.ndarray
        Input of any shape.
    axis : int, default -1
        Axis to normalise over.

    Returns
    -------
    numpy.ndarray
        Probabilities, the shape of ``x``.

    Examples
    --------
    >>> softmax(np.array([0.0, np.log(3.0)])).round(2).tolist()
    [0.25, 0.75]
    """
    return np.exp(log_softmax(x, axis))


def sigmoid(x: FloatArray) -> FloatArray:
    """The logistic function :math:`1 / (1 + e^{-x})`, without overflow for large ``|x|``.

    Parameters
    ----------
    x : numpy.ndarray
        Input of any shape.

    Returns
    -------
    numpy.ndarray
        Values from 0 to 1, the shape of ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(-np.abs(x))
    return np.asarray(np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e)), dtype=np.float64)


def central_difference(
    f: Callable[[FloatArray], float], x: FloatArray, eps: float = 1e-6
) -> FloatArray:
    """Numerical gradient :math:`(f(x + \\epsilon e_i) - f(x - \\epsilon e_i)) / 2\\epsilon`.

    The domain uses it to check its hand-written gradients, since it does not import
    the engine's ``gradcheck``.

    Parameters
    ----------
    f : callable
        Function of an array that returns a float.
    x : numpy.ndarray
        Point at which to take the gradient.
    eps : float, default 1e-6
        Step size.

    Returns
    -------
    numpy.ndarray
        The gradient, the shape of ``x``.

    Examples
    --------
    >>> central_difference(lambda v: float((v**2).sum()), np.array([1.0, -2.0])).round(6).tolist()
    [2.0, -4.0]
    """
    x = np.array(x, dtype=np.float64)
    grad = np.zeros_like(x)
    flat, g = x.reshape(-1), grad.reshape(-1)
    for i in range(flat.size):
        old = flat[i]
        flat[i] = old + eps
        up = f(x)
        flat[i] = old - eps
        down = f(x)
        flat[i] = old
        g[i] = (up - down) / (2 * eps)
    return grad
