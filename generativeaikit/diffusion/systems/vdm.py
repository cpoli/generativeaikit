"""Variational diffusion models: the likelihood bound in continuous time.

The noise level is described by ``gamma(t) = -log SNR(t)``, with ``alpha^2 = sigmoid(-gamma)`` and
``sigma^2 = sigmoid(gamma)``, for ``t`` in ``[0, 1]``.

References
----------
Kingma, D. P., Salimans, T., Poole, B. & Ho, J. (2021). Variational diffusion models. NeurIPS.
arXiv:2107.00630.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray

GammaFn = Callable[[FloatArray], FloatArray]
"""An increasing noise schedule ``gamma(t) = -log SNR(t)``, ``t`` in ``[0, 1]``."""

LevelDenoiseFn = Callable[[FloatArray, float, float], FloatArray]
"""A denoiser ``x0_hat(z, alpha, sigma)``, such as ``GaussianMixture.denoise``."""

__all__ = [
    "GammaFn",
    "LevelDenoiseFn",
    "gamma_scales",
    "linear_gamma",
    "low_variance_gamma",
    "vdm_bound",
    "vdm_loss",
]


def gamma_scales(gamma: FloatArray | float) -> tuple[FloatArray, FloatArray]:
    """``alpha = sqrt(sigmoid(-gamma))`` and ``sigma = sqrt(sigmoid(gamma))``.

    Parameters
    ----------
    gamma : float or ndarray
        Minus the log signal-to-noise ratio.

    Returns
    -------
    alpha : ndarray
        Signal scale, with the shape of `gamma`.
    sigma : ndarray
        Noise standard deviation, with the shape of `gamma`.

    Examples
    --------
    >>> a, s = gamma_scales(0.0)
    >>> bool(np.isclose(a**2, 0.5, rtol=1e-6) and np.isclose(s**2, 0.5, rtol=1e-6))
    True
    """
    g = np.asarray(gamma, dtype=np.float64)
    return np.exp(-0.5 * np.logaddexp(0, g)), np.exp(-0.5 * np.logaddexp(0, -g))


def linear_gamma(gamma_min: float = -10.0, gamma_max: float = 10.0) -> GammaFn:
    """The schedule ``gamma(t) = gamma_min + (gamma_max - gamma_min) t``.

    Parameters
    ----------
    gamma_min : float, default -10.0
        Value at ``t = 0``, almost no noise.
    gamma_max : float, default 10.0
        Value at ``t = 1``, almost no signal.

    Returns
    -------
    callable
        Schedule ``gamma(t)``.
    """

    def gamma(t: FloatArray) -> FloatArray:
        out: FloatArray = gamma_min + (gamma_max - gamma_min) * np.asarray(t, dtype=np.float64)
        return out

    return gamma


def _errors(
    denoise_fn: LevelDenoiseFn, x0: FloatArray, gamma: FloatArray, rng: np.random.Generator
) -> FloatArray:
    """``||x_0 - x0_hat(z)||^2`` with row ``i`` noised to ``gamma[i]``."""
    out = np.empty(len(x0))
    alpha, sigma = gamma_scales(gamma)
    noise = rng.standard_normal(x0.shape)
    for i in range(len(x0)):
        z = alpha[i] * x0[i : i + 1] + sigma[i] * noise[i : i + 1]
        out[i] = ((x0[i] - denoise_fn(z, float(alpha[i]), float(sigma[i]))[0]) ** 2).sum()
    return out


def vdm_loss(
    denoise_fn: LevelDenoiseFn,
    x0: FloatArray,
    gamma_fn: GammaFn,
    rng: np.random.Generator,
    T: int | None = None,
) -> FloatArray:
    """One-sample estimates of the diffusion loss (Kingma et al. 2021).

    In continuous time ``L = 1/2 E int gamma'(t) SNR(t) ||x_0 - x0_hat||^2 dt``, which depends on
    the schedule only through its end points. With `T` steps it is
    ``T/2 E (SNR(t - 1/T) - SNR(t)) ||x_0 - x0_hat||^2``.

    Parameters
    ----------
    denoise_fn : callable
        Denoiser ``x0_hat(z, alpha, sigma)``.
    x0 : ndarray
        Clean data, shape ``(n, d)``.
    gamma_fn : callable
        Schedule ``gamma(t)``, increasing.
    rng : numpy.random.Generator
        Source of the times and the noise. Times are evenly spaced with one random shift
        (appendix I.1), which lowers the variance of the mean.
    T : int, optional
        Number of steps. Default: continuous time.

    Returns
    -------
    ndarray
        Estimates in nats, shape ``(n,)``; their mean estimates the loss.
    """
    n = len(x0)
    t = rng.permutation((rng.random() + np.arange(n) / n) % 1.0)
    if T is None:
        h = 1e-5
        lo, hi = np.maximum(t - h, 0.0), np.minimum(t + h, 1.0)
        gamma = gamma_fn(t)
        weight = (gamma_fn(hi) - gamma_fn(lo)) / (hi - lo) * np.exp(-gamma)
    else:
        i = np.floor(t * T) + 1
        gamma = gamma_fn(i / T)
        weight = T * (np.exp(-gamma_fn((i - 1) / T)) - np.exp(-gamma))
    out: FloatArray = 0.5 * weight * _errors(denoise_fn, x0, gamma, rng)
    return out


def vdm_bound(
    denoise_fn: LevelDenoiseFn,
    x0: FloatArray,
    gamma_fn: GammaFn,
    rng: np.random.Generator,
    T: int | None = None,
) -> float:
    """The bound on ``-log p(x_0)``: prior, reconstruction and diffusion losses.

    The reconstruction term uses the Gaussian ``p(x_0 | z_0) = N(z_0 / alpha_0, sigma_0^2 /
    alpha_0^2)``, accurate when ``gamma(0)`` is very negative.

    Parameters
    ----------
    denoise_fn : callable
        Denoiser ``x0_hat(z, alpha, sigma)``.
    x0 : ndarray
        Clean data, shape ``(n, d)``.
    gamma_fn : callable
        Schedule ``gamma(t)``, increasing.
    rng : numpy.random.Generator
        Source of the times and the noise.
    T : int, optional
        Number of steps. Default: continuous time, the tightest bound for a good denoiser.

    Returns
    -------
    float
        Bound in nats per example, averaged over the data.
    """
    d = x0.shape[1]
    g0, g1 = gamma_fn(np.array([0.0, 1.0]))
    a1, s1 = gamma_scales(float(g1))
    prior = 0.5 * (d * (s1**2 - 1 - np.log(s1**2)) + a1**2 * (x0**2).sum(1).mean())
    reconstruction = 0.5 * d * (np.log(2 * np.pi) + 1 + g0)
    return float(prior + reconstruction + vdm_loss(denoise_fn, x0, gamma_fn, rng, T).mean())


def low_variance_gamma(
    denoise_fn: LevelDenoiseFn,
    x0: FloatArray,
    rng: np.random.Generator,
    gamma_min: float = -10.0,
    gamma_max: float = 10.0,
    bins: int = 40,
) -> GammaFn:
    """The schedule that minimizes the variance of :func:`vdm_loss`.

    The bound does not depend on the schedule, only the noise of its estimate does. The paper
    learns ``gamma`` by gradient descent on that variance; here the minimizer is computed
    directly, spending time in proportion to the root mean square of the loss at each level.

    Parameters
    ----------
    denoise_fn : callable
        Denoiser ``x0_hat(z, alpha, sigma)``.
    x0 : ndarray
        Clean data, shape ``(n, d)``; a few thousand points are enough.
    rng : numpy.random.Generator
        Source of the noise.
    gamma_min : float, default -10.0
        Value at ``t = 0``.
    gamma_max : float, default 10.0
        Value at ``t = 1``.
    bins : int, default 40
        Number of noise levels at which the loss is measured.

    Returns
    -------
    callable
        Piecewise linear schedule ``gamma(t)``.
    """
    edges = np.linspace(gamma_min, gamma_max, bins + 1)
    mid = np.repeat((edges[:-1] + edges[1:]) / 2, len(x0) // bins)
    loss = np.exp(-mid) * _errors(denoise_fn, x0[: len(mid)], mid, rng)
    rms = np.sqrt((loss.reshape(bins, -1) ** 2).mean(1))
    rms = np.maximum(rms, 1e-3 * rms.max())
    time = np.concatenate([[0.0], np.cumsum(rms) / rms.sum()])

    def gamma(t: FloatArray) -> FloatArray:
        out: FloatArray = np.interp(t, time, edges)
        return out

    return gamma
