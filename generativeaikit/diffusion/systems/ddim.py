"""Denoising diffusion implicit models: non-Markovian sampling and deterministic inversion.

References
----------
Song, J., Meng, C. & Ermon, S. (2021). Denoising diffusion implicit models. ICLR.
arXiv:2010.02502.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray, NoiseSchedule, Samples
from generativeaikit.diffusion.systems.schedules import EpsFn

__all__ = ["ddim_invert", "ddim_sample", "ddim_sigma"]


def ddim_sigma(schedule: NoiseSchedule, eta: float = 0.0) -> FloatArray:
    """``sigma_t(eta) = eta sqrt((1 - abar_{t-1})/(1 - abar_t)) sqrt(1 - abar_t/abar_{t-1})``.

    ``eta = 1`` is the DDPM posterior standard deviation ``sqrt(beta~_t)``; ``eta = 0`` is the
    deterministic DDIM (Song et al. 2021, eq. 16).

    Parameters
    ----------
    schedule : NoiseSchedule
        Forward process, possibly respaced.
    eta : float, default 0.0
        Amount of noise, from 0 (deterministic) to 1 (DDPM).

    Returns
    -------
    ndarray
        Standard deviations for ``t = 1 .. T``, shape ``(T,)``.

    Examples
    --------
    >>> from generativeaikit.diffusion import linear_schedule
    >>> s = linear_schedule(50)
    >>> bool(np.allclose(ddim_sigma(s, 1.0) ** 2, s.posterior_variance()))
    True
    """
    ab = schedule.alpha_bars
    out: FloatArray = eta * np.sqrt((1 - ab[:-1]) / (1 - ab[1:]) * (1 - ab[1:] / ab[:-1]))
    return out


def ddim_sample(
    eps_fn: EpsFn,
    x_T: FloatArray,
    schedule: NoiseSchedule,
    eta: float = 0.0,
    rng: np.random.Generator | None = None,
    save_every: int = 0,
) -> Samples:
    """``x_{t-1} = sqrt(abar_{t-1}) x0_hat + sqrt(1 - abar_{t-1} - sigma^2) eps + sigma z``.

    Pass a respaced schedule to skip steps; ``eta = 0`` makes the map ``x_T -> x_0``
    deterministic, which is what :func:`ddim_invert` runs backwards.

    Parameters
    ----------
    eps_fn : callable
        Noise predictor ``eps(x_t, t)``, with ``t`` a timestep of the original process.
    x_T : ndarray
        Starting noise, shape ``(n, ...)``.
    schedule : NoiseSchedule
        Forward process to reverse, possibly respaced.
    eta : float, default 0.0
        Amount of noise, from 0 (deterministic) to 1 (DDPM).
    rng : numpy.random.Generator, optional
        Source of the noise, required when `eta` is above 0.
    save_every : int, default 0
        Steps between two saved states; 0 keeps only the start and the end.

    Returns
    -------
    Samples
        Samples, saved states and number of network evaluations, ``T``.
    """
    sig = ddim_sigma(schedule, eta)
    if eta > 0 and rng is None:
        raise ValueError("eta > 0 needs an rng")
    ab = schedule.alpha_bars
    x = np.array(x_T, dtype=np.float64)
    path = [x]
    for t in range(schedule.T, 0, -1):
        eps = eps_fn(x, int(schedule.timesteps[t - 1]))
        x0 = (x - np.sqrt(1 - ab[t]) * eps) / np.sqrt(ab[t])
        s = sig[t - 1]
        x = np.sqrt(ab[t - 1]) * x0 + np.sqrt(1 - ab[t - 1] - s**2) * eps
        if s > 0 and rng is not None:
            x = x + s * rng.standard_normal(x.shape)
        if save_every and (t - 1) % save_every == 0:
            path.append(x)
    if path[-1] is not x:
        path.append(x)
    return Samples(x, np.stack(path), schedule.T)


def ddim_invert(eps_fn: EpsFn, x0: FloatArray, schedule: NoiseSchedule) -> Samples:
    """Run the deterministic DDIM ODE forwards, ``x_0 -> x_T`` (Song et al. 2021, section 4.3).

    Each step reuses the noise predicted at the current point, so inverting then sampling
    with the same schedule reconstructs ``x0`` up to the discretization error.

    Parameters
    ----------
    eps_fn : callable
        Noise predictor ``eps(x_t, t)``, with ``t`` a timestep of the original process.
    x0 : ndarray
        Clean data, shape ``(n, ...)``.
    schedule : NoiseSchedule
        Forward process, possibly respaced. More steps make the inversion more accurate.

    Returns
    -------
    Samples
        Latents ``x_T`` in `x` and every intermediate state in `path`, shape ``(T + 1, n, ...)``.

    Examples
    --------
    >>> from generativeaikit.diffusion import GaussianMixture, linear_schedule, mixture_eps, respace
    >>> base = linear_schedule(1000)
    >>> m = GaussianMixture(np.array([[-1.0, 0.0], [1.0, 0.0]]), np.ones(2) / 2, 0.3)
    >>> fn, s = mixture_eps(m, base), respace(base, 100)
    >>> x0 = m.sample(50, 0)[0]
    >>> back = ddim_sample(fn, ddim_invert(fn, x0, s).x, s).x
    >>> np.allclose(back, x0, rtol=1e-6, atol=0.05)
    True
    """
    ab = schedule.alpha_bars
    x = np.array(x0, dtype=np.float64)
    path = [x]
    for t in range(1, schedule.T + 1):
        eps = eps_fn(x, int(schedule.timesteps[t - 1]))
        x0_hat = (x - np.sqrt(1 - ab[t - 1]) * eps) / np.sqrt(ab[t - 1])
        x = np.sqrt(ab[t]) * x0_hat + np.sqrt(1 - ab[t]) * eps
        path.append(x)
    return Samples(x, np.stack(path), schedule.T)
