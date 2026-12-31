"""Score matching: implicit (Hyvarinen), denoising (Vincent) and noise-conditional (NCSN).

The closed-form fits use an exponential family ``log p(x) = theta . T(x) - log Z`` whose
statistics ``T`` are all monomials up to a degree: the score ``theta . grad T`` is linear in
``theta``, so both objectives are least-squares problems and ``Z`` is never needed.

References
----------
Hyvarinen, A. (2005). Estimation of non-normalized statistical models by score matching.
JMLR 6, 695-709.
Vincent, P. (2011). A connection between score matching and denoising autoencoders.
Neural Computation 23(7), 1661-1674.
Song, Y. & Ermon, S. (2019). Generative modeling by estimating gradients of the data
distribution. NeurIPS. arXiv:1907.05600.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, IntArray, ScoreMatchingFit

__all__ = [
    "dsm_fit",
    "dsm_loss",
    "ism_fit",
    "model_score",
    "monomials",
    "ncsn_sigmas",
    "noise_level",
    "polynomial_log_density",
    "polynomial_score",
]


def monomials(dim: int, degree: int) -> IntArray:
    """Exponent vectors ``alpha`` with ``1 <= |alpha| <= degree``, shape ``(m, dim)``.

    Parameters
    ----------
    dim : int
        Number of variables ``d``.
    degree : int
        Largest total degree, at least 1.

    Returns
    -------
    ndarray
        Integer exponents, one monomial per row. The constant is left out, since it does not change
        the score.

    Examples
    --------
    >>> monomials(2, 2).tolist()
    [[0, 1], [0, 2], [1, 0], [1, 1], [2, 0]]
    """
    rows = [a for a in product(range(degree + 1), repeat=dim) if 1 <= sum(a) <= degree]
    return np.array(rows, dtype=np.int64)


def _powers(x: FloatArray, alpha: IntArray) -> FloatArray:
    """``x^alpha`` for exponents that may be negative (those terms are multiplied by zero)."""
    safe = np.where(alpha[None] >= 0, alpha[None], 0)
    out: FloatArray = np.prod(x[:, None, :] ** safe, axis=2)
    return out


def _grad_lap(x: FloatArray, degree: int) -> tuple[FloatArray, FloatArray]:
    """``grad T`` as ``(n, m, d)`` and ``lap T`` as ``(n, m)``."""
    A = monomials(x.shape[1], degree)
    d = x.shape[1]
    grad = np.zeros((len(x), len(A), d))
    lap = np.zeros((len(x), len(A)))
    for i in range(d):
        e = np.eye(d, dtype=np.int64)[i]
        grad[:, :, i] = A[:, i] * _powers(x, A - e)
        lap += A[:, i] * (A[:, i] - 1) * _powers(x, A - 2 * e)
    return grad, lap


def polynomial_score(fit: ScoreMatchingFit, x: FloatArray) -> FloatArray:
    """The fitted score ``sum_j theta_j grad T_j(x)``, shape ``(n, d)``.

    Parameters
    ----------
    fit : ScoreMatchingFit
        Fit from :func:`ism_fit` or :func:`dsm_fit`.
    x : ndarray
        Points, shape ``(n, d)``, with the ``d`` of the fitted data.

    Returns
    -------
    ndarray
        Score at each point, shape ``(n, d)``.
    """
    grad, _ = _grad_lap(x, fit.degree)
    out: FloatArray = np.einsum("nmd,m->nd", grad, fit.theta)
    return out


def polynomial_log_density(fit: ScoreMatchingFit, x: FloatArray) -> FloatArray:
    """The unnormalized log density ``theta . T(x)``, shape ``(n,)``.

    Parameters
    ----------
    fit : ScoreMatchingFit
        Fit from :func:`ism_fit` or :func:`dsm_fit`.
    x : ndarray
        Points, shape ``(n, d)``, with the ``d`` of the fitted data.

    Returns
    -------
    ndarray
        Log density up to an additive constant, in nats, shape ``(n,)``.
    """
    out: FloatArray = _powers(x, monomials(x.shape[1], fit.degree)) @ fit.theta
    return out


def ism_fit(x: FloatArray, degree: int = 2, ridge: float = 1e-8) -> ScoreMatchingFit:
    """Minimize ``E[1/2 ||s(x)||^2 + tr grad s(x)]`` over ``theta`` in closed form.

    Hyvarinen (2005, theorem 1): up to a constant this equals the Fisher divergence
    ``E ||s - grad log p||^2 / 2``, without knowing ``grad log p``. With ``A = E[grad T grad
    T^T]`` and ``b = E[lap T]`` the minimizer is ``theta = -A^{-1} b``. At ``degree = 2`` the
    fit is the Gaussian with the sample mean and covariance.

    Parameters
    ----------
    x : ndarray
        Data, shape ``(n, d)``.
    degree : int, default 2
        Largest total degree of the statistics ``T``.
    ridge : float, default 1e-8
        Value added to the diagonal of ``A`` to keep it invertible.

    Returns
    -------
    ScoreMatchingFit
        Parameters, with the objective at the minimum.

    Examples
    --------
    >>> x = np.random.default_rng(0).normal(1.0, 2.0, (500, 1))
    >>> fit = ism_fit(x, 2)
    >>> bool(np.isclose(-2 * fit.theta[1], 1 / x.var()))
    True
    """
    grad, lap = _grad_lap(x, degree)
    A = np.einsum("nmd,nkd->mk", grad, grad) / len(x) + ridge * np.eye(grad.shape[1])
    b = lap.mean(0)
    theta = -np.linalg.solve(A, b)
    return ScoreMatchingFit(theta, float(0.5 * theta @ A @ theta + b @ theta), degree)


def dsm_fit(
    x: FloatArray, sigma: float, rng: np.random.Generator, degree: int = 2, draws: int = 1
) -> ScoreMatchingFit:
    """Minimize ``E ||s(x~) - grad log q(x~ | x)||^2 / 2`` with ``x~ = x + sigma z``.

    Vincent (2011): this denoising objective equals implicit score matching on the noised
    density ``q_sigma`` up to a constant, and its target ``-(x~ - x)/sigma^2`` needs no
    derivatives of the model. Least squares in ``theta``.

    Parameters
    ----------
    x : ndarray
        Data, shape ``(n, d)``.
    sigma : float
        Standard deviation of the added noise, positive.
    rng : numpy.random.Generator
        Source of the noise.
    degree : int, default 2
        Largest total degree of the statistics ``T``.
    draws : int, default 1
        Noise draws per data point; more draws make the fit less noisy.

    Returns
    -------
    ScoreMatchingFit
        Parameters of the score of the noised density, with the objective at the minimum.

    Examples
    --------
    >>> x = np.random.default_rng(0).normal(0.0, 1.0, (4000, 1))
    >>> fit = dsm_fit(x, 1.0, np.random.default_rng(1))
    >>> round(float(-2 * fit.theta[1]), 1)
    0.5
    """
    xs = np.repeat(x, draws, axis=0)
    z = rng.standard_normal(xs.shape)
    noisy = xs + sigma * z
    grad, _ = _grad_lap(noisy, degree)
    target = -z / sigma
    A = np.einsum("nmd,nkd->mk", grad, grad) / len(xs)
    c = np.einsum("nmd,nd->m", grad, target) / len(xs)
    theta = np.linalg.solve(A, c)
    resid = np.einsum("nmd,m->nd", grad, theta) - target
    return ScoreMatchingFit(theta, float(0.5 * (resid**2).sum(1).mean()), degree)


def ncsn_sigmas(sigma_max: float = 3.0, sigma_min: float = 0.01, levels: int = 10) -> FloatArray:
    """Geometric noise levels from ``sigma_max`` down to ``sigma_min`` (Song & Ermon 2019).

    Parameters
    ----------
    sigma_max : float, default 3.0
        Largest noise level, comparable to the spread of the data.
    sigma_min : float, default 0.01
        Smallest noise level, positive.
    levels : int, default 10
        Number of noise levels.

    Returns
    -------
    ndarray
        Decreasing noise levels, shape ``(levels,)``.
    """
    out: FloatArray = np.geomspace(sigma_max, sigma_min, levels)
    return out


def noise_level(sigma: FloatArray | float) -> FloatArray:
    """The network's noise input ``log(sigma) / 4`` (as in Karras et al. 2022).

    Parameters
    ----------
    sigma : float or ndarray
        Noise standard deviation, positive.

    Returns
    -------
    ndarray
        Network input, same shape as `sigma`.
    """
    out: FloatArray = np.log(np.asarray(sigma, dtype=np.float64)) / 4
    return out


def dsm_loss(
    model: nn.Module, x: FloatArray, sigmas: FloatArray, rng: np.random.Generator
) -> nn.Tensor:
    """NCSN's objective ``E_i sigma_i^2 E ||s_theta(x~, sigma_i) + z / sigma_i||^2``.

    The network outputs ``F = sigma s_theta``, so the weighted loss is ``||F + z||^2``
    (Song & Ermon 2019, eq. 6, with the ``s = F / sigma`` parameterization of Song & Ermon
    2020). One noise level from ``sigmas`` is drawn per example.

    Parameters
    ----------
    model : Module
        Network called as ``model(x~, log(sigma) / 4)``, returning ``(n, d)``.
    x : ndarray
        Batch of clean data, shape ``(n, d)``.
    sigmas : ndarray
        Noise levels to draw from, shape ``(levels,)``.
    rng : numpy.random.Generator
        Source of the noise levels and the noise.

    Returns
    -------
    Tensor
        Scalar loss: summed over the coordinates, averaged over the examples.

    Examples
    --------
    >>> from generativeaikit.diffusion import ScoreMLP
    >>> net = ScoreMLP(2, 16, depth=1, rng=0)
    >>> dsm_loss(net, np.zeros((4, 2)), np.array([0.1, 1.0]), np.random.default_rng(0)).shape
    ()
    """
    sig = sigmas[rng.integers(0, len(sigmas), size=len(x))]
    z = rng.standard_normal(x.shape)
    F = model(nn.Tensor(x + sig[:, None] * z), noise_level(sig))
    out: nn.Tensor = ((F + z) ** 2).sum(axis=1).mean()
    return out


def model_score(model: nn.Module) -> Callable[[FloatArray, float], FloatArray]:
    """Wrap a :func:`dsm_loss`-trained network as ``s(x, sigma) = F(x, sigma) / sigma``.

    Parameters
    ----------
    model : Module
        Trained network.

    Returns
    -------
    callable
        Score ``s(x, sigma)``: points ``(n, d)`` and one noise level in, ``(n, d)`` out. No
        gradients are recorded.
    """

    def score(x: FloatArray, sigma: float) -> FloatArray:
        with nn.no_grad():
            F = model(nn.Tensor(x), np.full(len(x), noise_level(sigma)))
        out: FloatArray = F.data / sigma
        return out

    return score
