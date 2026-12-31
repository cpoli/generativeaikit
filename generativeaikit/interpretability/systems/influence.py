"""Influence functions (Koh and Liang 2017): which training examples caused a prediction.

Removing one of ``n`` training examples moves the minimum of a regularized loss. To first
order the move is ``H^-1 g_i / n``, with ``g_i`` the example's gradient and ``H`` the Hessian
of the objective, so the change of any test loss follows without retraining. The softmax
regression used here is convex and small enough for an exact Hessian, and
:func:`leave_one_out` retrains to check the prediction.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.interpretability.core.base import FloatArray, IntArray

__all__ = ["fit_softmax", "influence_on_loss", "leave_one_out", "self_influence"]


def _probabilities(x: FloatArray, weight: FloatArray) -> FloatArray:
    z = x @ weight
    e = np.exp(z - z.max(axis=1, keepdims=True))
    out: FloatArray = e / e.sum(axis=1, keepdims=True)
    return out


def _gradients(x: FloatArray, y: IntArray, weight: FloatArray) -> FloatArray:
    error = _probabilities(x, weight) - np.eye(weight.shape[1])[y]
    out: FloatArray = (x[:, :, None] * error[:, None, :]).reshape(len(x), -1)
    return out


def _hessian(x: FloatArray, weight: FloatArray, l2: float, mask: FloatArray) -> FloatArray:
    p = _probabilities(x, weight)
    d, k = weight.shape
    curvature = p[:, :, None] * (np.eye(k)[None] - p[:, None, :]) * mask[:, None, None]
    h = np.einsum("ni,nj,nab->iajb", x, x, curvature, optimize=True) / len(x)
    out: FloatArray = h.reshape(d * k, d * k) + l2 * np.eye(d * k)
    return out


def _losses(x: FloatArray, y: IntArray, weight: FloatArray) -> FloatArray:
    out: FloatArray = -np.log(_probabilities(x, weight)[np.arange(len(x)), y])
    return out


def fit_softmax(
    x: FloatArray,
    y: IntArray,
    n_classes: int,
    l2: float = 1e-2,
    leave_out: int | None = None,
    start: FloatArray | None = None,
) -> FloatArray:
    """Softmax regression by Newton's method, to the exact minimum.

    Minimizes ``sum_i loss_i / n + l2 / 2 * |W|^2``. There is no intercept: append a column
    of ones to ``x`` for one.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` features.
    y : numpy.ndarray of int
        ``(n,)`` class labels.
    n_classes : int
        Number of classes ``c``.
    l2 : float, default 0.01
        Strength of the ridge penalty, positive so that the minimum is unique.
    leave_out : int, optional
        Row whose loss is dropped from the sum; the divisor stays ``n``.
    start : numpy.ndarray, optional
        ``(d, c)`` initial weights; zeros by default.

    Returns
    -------
    numpy.ndarray
        ``(d, c)`` weights.

    Raises
    ------
    ValueError
        If ``l2`` is not positive.
    RuntimeError
        If Newton's method does not converge, as can happen from a distant ``start``.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([[-1.0, 1.0], [1.0, 1.0]])
    >>> w = fit_softmax(x, np.array([0, 1]), 2)
    >>> (x @ w).argmax(axis=1).tolist()
    [0, 1]
    """
    x = _validation.array(np.asarray(x, dtype=float), "x", ndim=2)
    y = np.asarray(y, dtype=np.int64)
    _validation.integer(n_classes, "n_classes", minimum=2)
    if not l2 > 0:
        raise ValueError(f"l2 must be positive, got {l2}")
    mask = np.ones(len(x))
    if leave_out is not None:
        mask[leave_out] = 0.0
    weight = np.zeros((x.shape[1], n_classes)) if start is None else np.array(start, dtype=float)
    for _ in range(50):
        g = mask @ _gradients(x, y, weight) / len(x) + l2 * weight.ravel()
        step = np.linalg.solve(_hessian(x, weight, l2, mask), g)
        weight = weight - step.reshape(weight.shape)
        if np.abs(step).max() < 1e-10:
            return weight
    raise RuntimeError("Newton's method did not converge; try start=None or a larger l2")


def influence_on_loss(
    weight: FloatArray,
    x: FloatArray,
    y: IntArray,
    x_test: FloatArray,
    y_test: IntArray,
    l2: float = 1e-2,
) -> FloatArray:
    """Predicted change of each test loss if each training example were removed.

    ``g_test^T H^-1 g_i / n``: positive for a helpful example, whose removal raises the loss,
    and negative for a harmful one.

    Parameters
    ----------
    weight : numpy.ndarray
        ``(d, c)`` weights from :func:`fit_softmax`.
    x : numpy.ndarray
        ``(n, d)`` training features.
    y : numpy.ndarray of int
        ``(n,)`` training labels.
    x_test : numpy.ndarray
        ``(m, d)`` test features.
    y_test : numpy.ndarray of int
        ``(m,)`` test labels.
    l2 : float, default 0.01
        The ridge penalty used in the fit.

    Returns
    -------
    numpy.ndarray
        ``(m, n)`` changes of loss.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([[-1.0, 1.0], [1.0, 1.0]])
    >>> y = np.array([0, 1])
    >>> influence_on_loss(fit_softmax(x, y, 2), x, y, x, y).shape
    (2, 2)
    """
    hessian = _hessian(x, weight, l2, np.ones(len(x)))
    solved = np.linalg.solve(hessian, _gradients(x_test, y_test, weight).T)
    out: FloatArray = solved.T @ _gradients(x, y, weight).T / len(x)
    return out


def self_influence(weight: FloatArray, x: FloatArray, y: IntArray, l2: float = 1e-2) -> FloatArray:
    """Predicted rise of each training example's own loss if it were removed.

    A large value marks an example the model fits only because it was trained on it, often a
    wrong label.

    Parameters
    ----------
    weight : numpy.ndarray
        ``(d, c)`` weights from :func:`fit_softmax`.
    x : numpy.ndarray
        ``(n, d)`` training features.
    y : numpy.ndarray of int
        ``(n,)`` training labels.
    l2 : float, default 0.01
        The ridge penalty used in the fit.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` non-negative changes of loss.
    """
    g = _gradients(x, y, weight)
    solved = np.linalg.solve(_hessian(x, weight, l2, np.ones(len(x))), g.T).T
    out: FloatArray = (g * solved).sum(axis=1) / len(x)
    return out


def leave_one_out(
    weight: FloatArray,
    x: FloatArray,
    y: IntArray,
    x_test: FloatArray,
    y_test: IntArray,
    l2: float = 1e-2,
) -> FloatArray:
    """True change of each test loss, by retraining without each training example.

    Parameters
    ----------
    weight : numpy.ndarray
        ``(d, c)`` weights from :func:`fit_softmax`, the start of every refit.
    x : numpy.ndarray
        ``(n, d)`` training features.
    y : numpy.ndarray of int
        ``(n,)`` training labels.
    x_test : numpy.ndarray
        ``(m, d)`` test features.
    y_test : numpy.ndarray of int
        ``(m,)`` test labels.
    l2 : float, default 0.01
        The ridge penalty used in the fit.

    Returns
    -------
    numpy.ndarray
        ``(m, n)`` changes of loss, to compare with :func:`influence_on_loss`.
    """
    before = _losses(x_test, y_test, weight)
    k = weight.shape[1]
    refits = [fit_softmax(x, y, k, l2, leave_out=i, start=weight) for i in range(len(x))]
    return np.stack([_losses(x_test, y_test, w) - before for w in refits], axis=1)
