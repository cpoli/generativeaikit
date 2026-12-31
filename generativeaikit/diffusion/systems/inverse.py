"""Editing and inverse problems with a pretrained model: SDEdit, RePaint and DPS.

None of the three trains anything: they change what the sampler starts from or does between
two denoising steps.

References
----------
Meng, C. et al. (2022). SDEdit: guided image synthesis and editing with stochastic differential
equations. ICLR. arXiv:2108.01073.
Lugmayr, A. et al. (2022). RePaint: inpainting using denoising diffusion probabilistic models.
CVPR, 11451-11461. arXiv:2201.09865.
Chung, H. et al. (2023). Diffusion posterior sampling for general noisy inverse problems. ICLR.
arXiv:2209.14687.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray, GaussianMixture, NoiseSchedule
from generativeaikit.diffusion.systems.schedules import EpsFn, q_sample

__all__ = ["dps_sample", "linear_posterior", "repaint_sample", "sdedit"]


def _ancestral(
    eps_fn: EpsFn, x: FloatArray, k: int, schedule: NoiseSchedule, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """One DDPM step from ``t = k``: ``(x_{k-1}, predicted x_0)``."""
    ab, t = schedule.alpha_bars[k], int(schedule.timesteps[k - 1])
    x0 = (x - np.sqrt(1 - ab) * eps_fn(x, t)) / np.sqrt(ab)
    mean = schedule.posterior_mean(x0, x, k)
    if k == 1:
        return mean, x0
    return mean + np.sqrt(schedule.posterior_variance()[k - 1]) * rng.standard_normal(x.shape), x0


def sdedit(
    eps_fn: EpsFn, guide: FloatArray, schedule: NoiseSchedule, start: int, rng: np.random.Generator
) -> FloatArray:
    """Noise a guide part of the way, then denoise it (Meng et al. 2022).

    Parameters
    ----------
    eps_fn : callable
        Noise predictor ``eps(x_t, t)`` of the pretrained model.
    guide : ndarray
        Rough input to make realistic, shape ``(n, d)``.
    schedule : NoiseSchedule
        Forward process.
    start : int
        Step the guide is noised to, from 1 to ``T``. A small one stays faithful to
        the guide, a large one gives realistic samples that forget it.
    rng : numpy.random.Generator
        Source of the noise.

    Returns
    -------
    ndarray
        Edited samples, shape ``(n, d)``.
    """
    x = q_sample(guide, start, schedule, rng.standard_normal(guide.shape))
    for k in range(start, 0, -1):
        x, _ = _ancestral(eps_fn, x, k, schedule, rng)
    return x


def repaint_sample(
    eps_fn: EpsFn,
    known: FloatArray,
    mask: np.ndarray,
    schedule: NoiseSchedule,
    rng: np.random.Generator,
    resample: int = 1,
) -> FloatArray:
    """Fill in missing coordinates (Lugmayr et al. 2022, with jump length 1).

    At every level the known coordinates are replaced by a freshly noised copy. Stepping back
    up one level and denoising again, `resample` times in all, lets the unknown coordinates
    adapt to them.

    Parameters
    ----------
    eps_fn : callable
        Noise predictor ``eps(x_t, t)`` of the pretrained, unconditional model.
    known : ndarray
        Data whose known coordinates are kept, shape ``(n, d)``; the others are ignored.
    mask : ndarray
        True where a coordinate is known, booleans, broadcastable to ``(n, d)``.
    schedule : NoiseSchedule
        Forward process.
    rng : numpy.random.Generator
        Source of the noise.
    resample : int, default 1
        Times each level is denoised; 1 is plain replacement.

    Returns
    -------
    ndarray
        Completed samples, shape ``(n, d)``, equal to `known` where `mask` is true.
    """
    x = rng.standard_normal(known.shape)
    for k in range(schedule.T, 0, -1):
        for u in range(resample):
            x, _ = _ancestral(eps_fn, x, k, schedule, rng)
            if k == 1:
                break
            x = np.where(
                mask, q_sample(known, k - 1, schedule, rng.standard_normal(known.shape)), x
            )
            if u < resample - 1:
                b = schedule.betas[k - 1]
                x = np.sqrt(1 - b) * x + np.sqrt(b) * rng.standard_normal(x.shape)
    out: FloatArray = np.where(mask, known, x)
    return out


def dps_sample(
    eps_fn: EpsFn,
    y: FloatArray,
    A: FloatArray,
    schedule: NoiseSchedule,
    rng: np.random.Generator,
    scale: float = 0.1,
    h: float = 1e-4,
) -> FloatArray:
    """Diffusion posterior sampling for ``y = A x_0 + noise`` (Chung et al. 2023).

    After every DDPM step, ``x`` moves by ``-scale * grad ||y - A x0_hat(x_t)||^2 / ||y - A
    x0_hat||``. The gradient goes through the denoiser. Its Jacobian is symmetric for an exact
    score, so it is applied here by a central difference, with two more network calls, instead
    of backpropagation.

    Parameters
    ----------
    eps_fn : callable
        Noise predictor ``eps(x_t, t)`` of the pretrained, unconditional model.
    y : ndarray
        Measurements, shape ``(n, m)``.
    A : ndarray
        Measurement matrix, shape ``(m, d)``.
    schedule : NoiseSchedule
        Forward process.
    rng : numpy.random.Generator
        Source of the noise.
    scale : float, default 0.1
        Step size of the correction; 0 samples the unconditional model.
    h : float, default 1e-4
        Step of the finite difference.

    Returns
    -------
    ndarray
        Samples that agree with the measurements, shape ``(n, d)``.
    """
    x = rng.standard_normal((len(y), A.shape[1]))
    for k in range(schedule.T, 0, -1):
        ab, t = schedule.alpha_bars[k], int(schedule.timesteps[k - 1])
        x_next, x0 = _ancestral(eps_fn, x, k, schedule, rng)
        r = y - x0 @ A.T
        v = 2 * r @ A / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
        d_eps = (eps_fn(x + h * v, t) - eps_fn(x - h * v, t)) / (2 * h)
        x = x_next + scale * (v - np.sqrt(1 - ab) * d_eps) / np.sqrt(ab)
    return x


def linear_posterior(
    mixture: GaussianMixture, y: FloatArray, A: FloatArray, noise_std: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The exact posterior of a mixture given one measurement ``y = A x + noise``.

    It is again a mixture, with the same covariance for every component.

    Parameters
    ----------
    mixture : GaussianMixture
        Prior on ``x``.
    y : ndarray
        One measurement, shape ``(m,)``.
    A : ndarray
        Measurement matrix, shape ``(m, d)``.
    noise_std : float
        Standard deviation of the measurement noise.

    Returns
    -------
    weights : ndarray
        Posterior weight of each component, shape ``(K,)``.
    means : ndarray
        Posterior mean of each component, shape ``(K, d)``.
    cov : ndarray
        Covariance within a component, shape ``(d, d)``.

    Examples
    --------
    >>> from generativeaikit.diffusion import GaussianMixture
    >>> m = GaussianMixture(np.array([[-1.0, 0.0], [1.0, 0.0]]), np.ones(2) / 2, 1.0)
    >>> w, mu, cov = linear_posterior(m, np.array([0.0]), np.array([[1.0, 0.0]]), 1.0)
    >>> w.tolist(), mu.tolist()
    ([0.5, 0.5], [[-0.5, 0.0], [0.5, 0.0]])
    """
    v = mixture.std**2
    S = v * A @ A.T + noise_std**2 * np.eye(len(A))
    gain = v * np.linalg.solve(S, A).T
    r = y - mixture.means @ A.T
    logw = np.log(mixture.weights) - 0.5 * np.einsum("ki,ki->k", r, np.linalg.solve(S, r.T).T)
    w = np.exp(logw - logw.max())
    cov: FloatArray = v * (np.eye(A.shape[1]) - gain @ A)
    return w / w.sum(), mixture.means + r @ gain.T, cov
