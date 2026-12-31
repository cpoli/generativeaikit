"""Improved DDPM: interpolated reverse variances and their optimum on Gaussian data.

References
----------
Nichol, A. & Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. ICML.
arXiv:2102.09672.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray, NoiseSchedule

__all__ = [
    "clipped_posterior_variance",
    "gaussian_reverse_variance",
    "interpolated_variance",
    "optimal_interpolation",
]


def clipped_posterior_variance(schedule: NoiseSchedule) -> FloatArray:
    """``beta~_t`` with its zero at ``t = 1`` replaced by ``beta~_2`` (as in the paper's code).

    Parameters
    ----------
    schedule : NoiseSchedule
        Forward process. With a single step, ``beta_1`` is returned.

    Returns
    -------
    ndarray
        Positive variances for ``t = 1 .. T``, shape ``(T,)``, whose logarithm is finite.
    """
    v: FloatArray = schedule.posterior_variance().copy()
    if len(v) > 1:
        v[0] = v[1]
    else:
        v[0] = schedule.betas[0]
    return v


def interpolated_variance(v: FloatArray | float, schedule: NoiseSchedule) -> FloatArray:
    """``Sigma_theta = exp(v log beta_t + (1 - v) log beta~_t)``, ``v`` in ``[0, 1]`` (eq. 15).

    Parameters
    ----------
    v : float or ndarray
        Interpolation weight: one for all steps, or shape ``(T,)``.
    schedule : NoiseSchedule
        Forward process.

    Returns
    -------
    ndarray
        Reverse variances for ``t = 1 .. T``, shape ``(T,)``.

    Examples
    --------
    >>> from generativeaikit.diffusion import linear_schedule
    >>> s = linear_schedule(10)
    >>> bool(np.allclose(interpolated_variance(1.0, s), s.betas))
    True
    """
    lo = np.log(clipped_posterior_variance(schedule))
    out: FloatArray = np.exp(np.asarray(v) * np.log(schedule.betas) + (1 - np.asarray(v)) * lo)
    return out


def gaussian_reverse_variance(schedule: NoiseSchedule, data_var: float) -> FloatArray:
    """The true ``Var[x_{t-1} | x_t]`` per dimension when the data is ``N(m, data_var I)``.

    It is ``beta~_t + c_t^2 Var[x0 | x_t]`` with ``c_t = sqrt(abar_{t-1}) beta_t / (1 -
    abar_t)`` and ``Var[x0 | x_t] = v (1 - abar_t) / (abar_t v + 1 - abar_t)``: ``beta_t``
    when ``data_var = 1`` and ``beta~_t`` when ``data_var = 0``.

    Parameters
    ----------
    schedule : NoiseSchedule
        Forward process.
    data_var : float
        Variance of each coordinate of the data, 0 or more.

    Returns
    -------
    ndarray
        Reverse variances for ``t = 1 .. T``, shape ``(T,)``.

    Examples
    --------
    >>> from generativeaikit.diffusion import linear_schedule
    >>> s = linear_schedule(20, 1e-2, 0.2)
    >>> bool(np.allclose(gaussian_reverse_variance(s, 1.0), s.betas))
    True
    """
    ab, b = schedule.alpha_bars, schedule.betas
    c = np.sqrt(ab[:-1]) * b / (1 - ab[1:])
    post = data_var * (1 - ab[1:]) / (ab[1:] * data_var + 1 - ab[1:])
    out: FloatArray = schedule.posterior_variance() + c**2 * post
    return out


def optimal_interpolation(schedule: NoiseSchedule, target: FloatArray) -> FloatArray:
    """The ``v`` per step whose :func:`interpolated_variance` equals ``target``, in [0, 1].

    Parameters
    ----------
    schedule : NoiseSchedule
        Forward process.
    target : ndarray
        Reverse variances to match, positive, shape ``(T,)``.

    Returns
    -------
    ndarray
        Weights for ``t = 1 .. T``, shape ``(T,)``. A target outside the two bounds is matched by
        the nearer one.
    """
    lo, hi = np.log(clipped_posterior_variance(schedule)), np.log(schedule.betas)
    out: FloatArray = np.clip((np.log(target) - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1)
    return out
