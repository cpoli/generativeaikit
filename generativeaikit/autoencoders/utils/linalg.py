"""Linear algebra and log-space helpers for :mod:`generativeaikit.autoencoders`."""

from __future__ import annotations

import numpy as np

from ... import _validation
from ..core.base import FloatArray

__all__ = [
    "linear_gaussian_log_likelihood",
    "log_mean_exp",
    "logsumexp",
    "pca",
    "principal_angles",
    "softplus",
]


def logsumexp(x: FloatArray, axis: int = -1) -> FloatArray:
    """``log(sum(exp(x)))`` along ``axis`` without overflow.

    Parameters
    ----------
    x : numpy.ndarray
        Log-values, of any shape.
    axis : int
        The axis to sum over.

    Returns
    -------
    numpy.ndarray
        The shape of ``x`` without ``axis``.

    Examples
    --------
    >>> import numpy as np
    >>> round(float(logsumexp(np.array([1000.0, 1000.0]))) - 1000.0, 6)
    0.693147
    """
    m = np.max(x, axis=axis, keepdims=True)
    out: FloatArray = np.squeeze(m, axis=axis) + np.log(np.exp(x - m).sum(axis=axis))
    return out


def log_mean_exp(x: FloatArray, axis: int = -1) -> FloatArray:
    """``log(mean(exp(x)))`` along ``axis``: how importance-weighted bounds average.

    Parameters
    ----------
    x : numpy.ndarray
        Log-values, of any shape.
    axis : int
        The axis to average over.

    Returns
    -------
    numpy.ndarray
        The shape of ``x`` without ``axis``.

    Examples
    --------
    >>> import numpy as np
    >>> float(log_mean_exp(np.log(np.array([1.0, 3.0]))))  # log 2
    0.6931471805599453
    """
    out: FloatArray = logsumexp(x, axis=axis) - np.log(x.shape[axis])
    return out


def softplus(x: FloatArray) -> FloatArray:
    """``log(1 + exp(x))`` computed stably; ``-softplus(-x)`` is ``log sigmoid(x)``.

    Parameters
    ----------
    x : numpy.ndarray
        Values of any shape.

    Returns
    -------
    numpy.ndarray
        Positive values of the same shape.

    Examples
    --------
    >>> import numpy as np
    >>> softplus(np.array([0.0, 800.0])).round(6).tolist()
    [0.693147, 800.0]
    """
    out: FloatArray = np.logaddexp(0.0, x)
    return out


def pca(x: FloatArray, k: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Principal component analysis by the singular value decomposition.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` data.
    k : int
        The number of components, at most ``min(n, d)``.

    Returns
    -------
    components : numpy.ndarray
        ``(d, k)`` orthonormal principal directions, by decreasing variance.
    mean : numpy.ndarray
        ``(d,)`` the data mean.
    variance : numpy.ndarray
        ``(k,)`` the variance along each direction (divisor ``n``).

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.1], [0.0, -0.1]])
    >>> components, mean, variance = pca(x, 1)
    >>> np.abs(components.ravel()).round(6), variance.round(6)
    (array([1., 0.]), array([0.5]))
    """
    _validation.array(x, "x", ndim=2, kind="f")
    _validation.integer(k, "k", minimum=1)
    if k > min(x.shape):
        raise ValueError("k must be at most min(n, d)")
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    return vt[:k].T, mean, s[:k] ** 2 / x.shape[0]


def principal_angles(a: FloatArray, b: FloatArray) -> FloatArray:
    """The principal angles between the column spaces of ``a`` and ``b``.

    The cosines are the singular values of :math:`Q_a^\\top Q_b` for orthonormal bases
    :math:`Q_a, Q_b` (Björck and Golub 1973, *Math. Comp.* 27, 579).

    Parameters
    ----------
    a, b : numpy.ndarray
        ``(d, k)`` matrices of full column rank.

    Returns
    -------
    numpy.ndarray
        ``(k,)`` angles in radians, increasing; all zero when the spans coincide.

    Examples
    --------
    >>> import numpy as np
    >>> principal_angles(np.array([[1.0], [0.0]]), np.array([[1.0], [1.0]])).round(6)
    array([0.785398])
    """
    _validation.array(a, "a", ndim=2, kind="f")
    _validation.array(b, "b", shape=(a.shape[0], None), kind="f")
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    cosines = np.linalg.svd(qa.T @ qb, compute_uv=False)
    angles: FloatArray = np.sort(np.arccos(np.clip(cosines, -1.0, 1.0)))
    return angles


def linear_gaussian_log_likelihood(
    x: FloatArray, weights: FloatArray, bias: FloatArray, noise_var: float
) -> FloatArray:
    """The exact :math:`\\log p(x)` of a linear-Gaussian latent variable model.

    With :math:`z \\sim \\mathcal N(0, I)` and :math:`x = W z + b + \\varepsilon`,
    :math:`\\varepsilon \\sim \\mathcal N(0, \\sigma^2 I)`, the marginal is
    :math:`\\mathcal N(b, W W^\\top + \\sigma^2 I)` (Tipping and Bishop 1999, *JRSS B* 61, 611).

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` observations.
    weights : numpy.ndarray
        ``(d, k)`` the loading matrix :math:`W`.
    bias : numpy.ndarray
        ``(d,)`` the mean :math:`b`.
    noise_var : float
        :math:`\\sigma^2 > 0`.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log densities in nats.

    Examples
    --------
    >>> import numpy as np
    >>> ll = linear_gaussian_log_likelihood(np.zeros((1, 1)), np.ones((1, 1)), np.zeros(1), 1.0)
    >>> float(ll[0])
    -1.2655121234846454
    """
    _validation.array(x, "x", ndim=2, kind="f")
    d = x.shape[1]
    _validation.array(weights, "weights", shape=(d, None), kind="f")
    _validation.array(bias, "bias", shape=(d,), kind="f")
    _validation.positive(noise_var, "noise_var")
    cov = weights @ weights.T + noise_var * np.eye(d)
    _, logdet = np.linalg.slogdet(cov)
    r = x - bias
    maha = np.einsum("ni,ni->n", r, np.linalg.solve(cov, r.T).T)
    out: FloatArray = -0.5 * (d * np.log(2 * np.pi) + logdet + maha)
    return out
