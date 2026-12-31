"""Forward noising processes: the linear and cosine schedules, respacing and exact noise.

References
----------
Ho, J., Jain, A. & Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS.
Nichol, A. & Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. ICML.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit._validation import integer, positive
from generativeaikit.diffusion.core.base import FloatArray, GaussianMixture, IntArray, NoiseSchedule

__all__ = [
    "EpsFn",
    "cosine_schedule",
    "linear_schedule",
    "mixture_eps",
    "mixture_from_points",
    "q_sample",
    "respace",
    "schedule_from_alpha_bars",
    "snr",
]

EpsFn = Callable[[FloatArray, int], FloatArray]
"""A noise predictor ``eps(x_t, t)``, ``t`` a timestep of the original process."""


def schedule_from_alpha_bars(
    alpha_bars: FloatArray, timesteps: IntArray | None = None
) -> NoiseSchedule:
    """Build a :class:`NoiseSchedule` from ``alpha_bars`` of length ``T + 1`` (first entry 1).

    Parameters
    ----------
    alpha_bars : ndarray
        Decreasing products ``abar_0 .. abar_T``, shape ``(T + 1,)``, starting at 1.
    timesteps : ndarray, optional
        Timestep of the original process each step stands for, shape ``(T,)``. Default: ``1 .. T``.

    Returns
    -------
    NoiseSchedule
        Schedule with ``beta_t = 1 - abar_t / abar_{t-1}``.
    """
    ab = np.asarray(alpha_bars, dtype=np.float64)
    betas = 1 - ab[1:] / ab[:-1]
    steps = np.arange(1, len(betas) + 1) if timesteps is None else timesteps
    return NoiseSchedule(betas, ab, np.asarray(steps, dtype=np.int64))


def linear_schedule(T: int = 1000, beta_1: float = 1e-4, beta_T: float = 0.02) -> NoiseSchedule:
    """DDPM's ``beta_t`` linear from ``beta_1`` to ``beta_T`` (Ho et al. 2020, section 4).

    Parameters
    ----------
    T : int, default 1000
        Number of steps, at least 1.
    beta_1 : float, default 1e-4
        Noise variance of the first step.
    beta_T : float, default 0.02
        Noise variance of the last step, below 1. With fewer steps, use a larger value, so that
        ``abar_T`` still ends near 0.

    Returns
    -------
    NoiseSchedule
        Schedule of `T` steps.

    Examples
    --------
    >>> s = linear_schedule(1000)
    >>> s.T, round(float(s.alpha_bars[-1]), 6)
    (1000, 4e-05)
    """
    integer(T, "T", minimum=1)
    positive(beta_1, "beta_1")
    positive(beta_T, "beta_T")
    betas = np.linspace(beta_1, beta_T, T)
    ab = np.concatenate([[1.0], np.cumprod(1 - betas)])
    return NoiseSchedule(betas, ab, np.arange(1, T + 1, dtype=np.int64))


def cosine_schedule(T: int = 1000, s: float = 0.008, max_beta: float = 0.999) -> NoiseSchedule:
    """``abar_t = f(t) / f(0)``, ``f(t) = cos^2(pi/2 (t/T + s)/(1 + s))`` (Nichol & Dhariwal 2021).

    ``beta_t`` is clipped at ``max_beta`` so the last step stays finite.

    Parameters
    ----------
    T : int, default 1000
        Number of steps, at least 1.
    s : float, default 0.008
        Offset that keeps the first noise steps from being vanishingly small.
    max_beta : float, default 0.999
        Largest noise variance of a step, below 1.

    Returns
    -------
    NoiseSchedule
        Schedule of `T` steps.

    Examples
    --------
    >>> s = cosine_schedule(100)
    >>> bool(s.alpha_bars[50] > linear_schedule(100, 1e-2, 0.2).alpha_bars[50])
    True
    """
    integer(T, "T", minimum=1)
    f = np.cos(0.5 * np.pi * (np.arange(T + 1) / T + s) / (1 + s)) ** 2
    betas = np.minimum(1 - f[1:] / f[:-1], max_beta)
    ab = np.concatenate([[1.0], np.cumprod(1 - betas)])
    return NoiseSchedule(betas, ab, np.arange(1, T + 1, dtype=np.int64))


def respace(schedule: NoiseSchedule, steps: int) -> NoiseSchedule:
    """Keep ``steps`` evenly spaced timesteps (always including ``T``) of a schedule.

    The new betas are ``1 - abar_{t_i} / abar_{t_{i-1}}``, so the respaced process has the
    same marginals at the kept timesteps (Nichol & Dhariwal 2021, section 4).

    Parameters
    ----------
    schedule : NoiseSchedule
        Schedule to thin out.
    steps : int
        Number of steps to keep, from 1 to ``schedule.T``.

    Returns
    -------
    NoiseSchedule
        Schedule of `steps` steps, whose `timesteps` are the kept timesteps as numbered in
        `schedule`.
    """
    integer(steps, "steps", minimum=1)
    if steps > schedule.T:
        raise ValueError(f"cannot respace {schedule.T} steps into {steps}")
    keep = np.unique(np.round(np.linspace(0, schedule.T, steps + 1)).astype(np.int64))
    return schedule_from_alpha_bars(schedule.alpha_bars[keep], keep[1:])


def snr(schedule: NoiseSchedule) -> FloatArray:
    """The signal-to-noise ratio ``abar_t / (1 - abar_t)`` for ``t = 1 .. T``.

    Parameters
    ----------
    schedule : NoiseSchedule
        Forward process.

    Returns
    -------
    ndarray
        Ratios, shape ``(T,)``, decreasing with ``t``.
    """
    ab = schedule.alpha_bars[1:]
    out: FloatArray = ab / (1 - ab)
    return out


def q_sample(
    x0: FloatArray, t: IntArray | int, schedule: NoiseSchedule, eps: FloatArray
) -> FloatArray:
    """``x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps``, with ``t`` per example or shared.

    Parameters
    ----------
    x0 : ndarray
        Clean data, shape ``(n, ...)``.
    t : int or ndarray
        Step from 0 to ``T``: one for all examples, or shape ``(n,)``.
    schedule : NoiseSchedule
        Forward process.
    eps : ndarray
        Standard normal noise, same shape as `x0`.

    Returns
    -------
    ndarray
        Noised data, same shape as `x0`.
    """
    ab = schedule.alpha_bars[np.asarray(t)].reshape(-1, *([1] * (x0.ndim - 1)))
    out: FloatArray = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
    return out


def mixture_from_points(x: FloatArray, labels: IntArray, std: float) -> GaussianMixture:
    """The mixture whose components sit at the per-label means of ``x`` with weights by count.

    For the 2D ``generativeaikit.datasets.gaussian_mixture`` this recovers its generating mixture
    up to sampling error; pass the generator's ``scale`` as ``std``.

    Parameters
    ----------
    x : ndarray
        Points, shape ``(n, d)``.
    labels : ndarray
        Component of each point, shape ``(n,)``.
    std : float
        Standard deviation given to every component; it is not estimated from `x`.

    Returns
    -------
    GaussianMixture
        Mixture with one component per distinct label, in increasing order.
    """
    ks = np.unique(labels)
    means = np.stack([x[labels == k].mean(0) for k in ks])
    weights = np.array([(labels == k).mean() for k in ks])
    return GaussianMixture(means, weights, float(std))


def mixture_eps(mixture: GaussianMixture, schedule: NoiseSchedule) -> EpsFn:
    """The exact noise predictor ``eps*(x_t, t) = -sqrt(1 - abar_t) grad log p_t(x_t)``.

    ``schedule`` is the original process; respaced samplers pass original timesteps.

    Parameters
    ----------
    mixture : GaussianMixture
        Distribution of the clean data.
    schedule : NoiseSchedule
        Original forward process, not a respaced one.

    Returns
    -------
    callable
        Noise predictor ``eps(x, t)``: points ``(n, d)`` and an integer timestep in, noise ``(n,
        d)`` out.
    """

    def eps(x: FloatArray, t: int) -> FloatArray:
        a, s = float(np.sqrt(schedule.alpha_bars[t])), float(np.sqrt(1 - schedule.alpha_bars[t]))
        out: FloatArray = -s * mixture.noised(a, s).score(x)
        return out

    return eps
