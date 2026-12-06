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
    """Build a :class:`NoiseSchedule` from ``alpha_bars`` of length ``T + 1`` (first entry 1)."""
    ab = np.asarray(alpha_bars, dtype=np.float64)
    betas = 1 - ab[1:] / ab[:-1]
    steps = np.arange(1, len(betas) + 1) if timesteps is None else timesteps
    return NoiseSchedule(betas, ab, np.asarray(steps, dtype=np.int64))


def linear_schedule(T: int = 1000, beta_1: float = 1e-4, beta_T: float = 0.02) -> NoiseSchedule:
    """DDPM's ``beta_t`` linear from ``beta_1`` to ``beta_T`` (Ho et al. 2020, section 4).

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
    """
    integer(steps, "steps", minimum=1)
    if steps > schedule.T:
        raise ValueError(f"cannot respace {schedule.T} steps into {steps}")
    keep = np.unique(np.round(np.linspace(0, schedule.T, steps + 1)).astype(np.int64))
    return schedule_from_alpha_bars(schedule.alpha_bars[keep], keep[1:])


def snr(schedule: NoiseSchedule) -> FloatArray:
    """The signal-to-noise ratio ``abar_t / (1 - abar_t)`` for ``t = 1 .. T``."""
    ab = schedule.alpha_bars[1:]
    out: FloatArray = ab / (1 - ab)
    return out


def q_sample(
    x0: FloatArray, t: IntArray | int, schedule: NoiseSchedule, eps: FloatArray
) -> FloatArray:
    """``x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps``, with ``t`` per example or shared."""
    ab = schedule.alpha_bars[np.asarray(t)].reshape(-1, *([1] * (x0.ndim - 1)))
    out: FloatArray = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
    return out


def mixture_from_points(x: FloatArray, labels: IntArray, std: float) -> GaussianMixture:
    """The mixture whose components sit at the per-label means of ``x`` with weights by count.

    For the 2D ``generativeaikit.datasets.gaussian_mixture`` this recovers its generating mixture
    up to sampling error; pass the generator's ``scale`` as ``std``.
    """
    ks = np.unique(labels)
    means = np.stack([x[labels == k].mean(0) for k in ks])
    weights = np.array([(labels == k).mean() for k in ks])
    return GaussianMixture(means, weights, float(std))


def mixture_eps(mixture: GaussianMixture, schedule: NoiseSchedule) -> EpsFn:
    """The exact noise predictor ``eps*(x_t, t) = -sqrt(1 - abar_t) grad log p_t(x_t)``.

    ``schedule`` is the original process; respaced samplers pass original timesteps.
    """

    def eps(x: FloatArray, t: int) -> FloatArray:
        a, s = float(np.sqrt(schedule.alpha_bars[t])), float(np.sqrt(1 - schedule.alpha_bars[t]))
        out: FloatArray = -s * mixture.noised(a, s).score(x)
        return out

    return eps
