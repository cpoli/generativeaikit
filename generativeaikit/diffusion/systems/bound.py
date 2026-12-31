"""The variational bound of a diffusion model (Sohl-Dickstein et al. 2015).

References
----------
Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N. & Ganguli, S. (2015). Deep unsupervised
learning using nonequilibrium thermodynamics. ICML. arXiv:1503.03585.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray, NoiseSchedule, VariationalBound
from generativeaikit.diffusion.systems.ddpm import reverse_variance
from generativeaikit.diffusion.systems.schedules import EpsFn, q_sample

__all__ = ["gaussian_kl", "variational_bound"]


def gaussian_kl(m1: FloatArray, v1: FloatArray, m2: FloatArray, v2: FloatArray) -> FloatArray:
    """``KL(N(m1, v1) || N(m2, v2))`` elementwise for diagonal Gaussians.

    Parameters
    ----------
    m1 : ndarray
        Means of the first Gaussian.
    v1 : ndarray
        Variances of the first Gaussian, positive.
    m2 : ndarray
        Means of the second Gaussian.
    v2 : ndarray
        Variances of the second Gaussian, positive.

    Returns
    -------
    ndarray
        Divergence of each coordinate in nats, with the broadcast shape of the inputs. Sum over the
        coordinates for the divergence of the vectors.

    Examples
    --------
    >>> float(gaussian_kl(np.zeros(1), np.ones(1), np.zeros(1), np.ones(1))[0])
    0.0
    """
    out: FloatArray = 0.5 * (np.log(v2 / v1) + (v1 + (m1 - m2) ** 2) / v2 - 1)
    return out


def _per_example(a: FloatArray) -> FloatArray:
    out: FloatArray = a.reshape(len(a), -1).sum(1)
    return out


def variational_bound(
    eps_fn: EpsFn,
    x0: FloatArray,
    schedule: NoiseSchedule,
    rng: np.random.Generator,
    variance: str | FloatArray = "beta",
) -> VariationalBound:
    """A one-sample-per-step Monte Carlo estimate of ``-log p(x0) <= L_T + sum L_{t-1} + L_0``.

    Every reverse kernel is ``N(mu_theta(x_t, t), sigma_t^2 I)`` with the mean of
    :func:`~generativeaikit.diffusion.ddpm_sample`; ``L_0`` is the continuous Gaussian density of
    ``x0`` (no discretization). A zero ``sigma_1^2`` (the posterior variance at ``t = 1``)
    is replaced by ``beta_1``. When the reverse kernels are the true ones, as for Gaussian
    data with :func:`~generativeaikit.diffusion.gaussian_reverse_variance`, the bound is tight up to
    the prior mismatch.

    Parameters
    ----------
    eps_fn : callable
        Noise predictor ``eps(x_t, t)``, with ``t`` a timestep of the original process.
    x0 : ndarray
        Clean data, shape ``(n, ...)``.
    schedule : NoiseSchedule
        Forward process, with at least 2 steps.
    rng : numpy.random.Generator
        Source of the noise.
    variance : str or ndarray, default "beta"
        Reverse variances: ``"beta"``, ``"posterior"`` or an array of shape ``(T,)``.

    Returns
    -------
    VariationalBound
        Terms of the bound, averaged over the data, in nats per example.

    Examples
    --------
    >>> from generativeaikit.diffusion import GaussianMixture, linear_schedule, mixture_eps
    >>> s = linear_schedule(50, 1e-3, 0.3)
    >>> m = GaussianMixture(np.zeros((1, 2)), np.ones(1), 1.0)
    >>> b = variational_bound(mixture_eps(m, s), m.sample(500, 0)[0], s, np.random.default_rng(0))
    >>> bool(b.total >= -m.log_prob(m.sample(500, 0)[0]).mean() - 0.05)
    True
    """
    var = reverse_variance(schedule, variance).copy()
    if var[0] <= 0:
        var[0] = schedule.betas[0]
    ab = schedule.alpha_bars
    post_var = schedule.posterior_variance()

    def mean(xt: FloatArray, t: int) -> FloatArray:
        eps = eps_fn(xt, int(schedule.timesteps[t - 1]))
        x0_hat = (xt - np.sqrt(1 - ab[t]) * eps) / np.sqrt(ab[t])
        return schedule.posterior_mean(x0_hat, xt, t)

    T = schedule.T
    mT = np.sqrt(ab[T]) * x0
    prior = _per_example(gaussian_kl(mT, np.full_like(x0, 1 - ab[T]), 0 * x0, np.ones_like(x0)))
    terms = np.zeros(T - 1)
    for t in range(2, T + 1):
        xt = q_sample(x0, t, schedule, rng.standard_normal(x0.shape))
        mq = schedule.posterior_mean(x0, xt, t)
        kl = gaussian_kl(
            mq, np.full_like(x0, post_var[t - 1]), mean(xt, t), np.full_like(x0, var[t - 1])
        )
        terms[t - 2] = _per_example(kl).mean()
    x1 = q_sample(x0, 1, schedule, rng.standard_normal(x0.shape))
    nll = 0.5 * ((x0 - mean(x1, 1)) ** 2 / var[0] + np.log(2 * np.pi * var[0]))
    return VariationalBound(float(prior.mean()), terms, float(_per_example(nll).mean()))
