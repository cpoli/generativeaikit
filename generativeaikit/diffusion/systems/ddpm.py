"""Denoising diffusion probabilistic models: the epsilon loss and ancestral sampling.

References
----------
Ho, J., Jain, A. & Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS.
arXiv:2006.11239.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, IntArray, NoiseSchedule, Samples
from generativeaikit.diffusion.systems.schedules import EpsFn, q_sample

__all__ = ["ddpm_loss", "ddpm_sample", "model_eps", "reverse_variance"]


def ddpm_loss(
    model: nn.Module,
    x0: FloatArray,
    schedule: NoiseSchedule,
    rng: np.random.Generator,
    y: IntArray | None = None,
    p_uncond: float = 0.0,
    null_class: int = 0,
) -> nn.Tensor:
    """``L_simple = E ||eps - eps_theta(x_t, t)||^2`` with ``t`` uniform (Ho et al. 2020, eq. 14).

    The network is called as ``model(x_t, t / T, y)``. With ``p_uncond > 0`` each label is
    replaced by ``null_class`` with that probability, training the conditional and the
    unconditional model at once (Ho & Salimans 2022).

    Parameters
    ----------
    model : Module
        Noise network called as ``model(x_t, t / T, y)``, such as a
        :class:`~generativeaikit.diffusion.ScoreMLP`.
    x0 : ndarray
        Batch of clean data, shape ``(n, ...)``.
    schedule : NoiseSchedule
        Forward process.
    rng : numpy.random.Generator
        Source of the timesteps, the noise and the dropped labels.
    y : ndarray, optional
        Class of each example, integers, shape ``(n,)``. Default: unconditional.
    p_uncond : float, default 0.0
        Probability of replacing a label by `null_class`.
    null_class : int, default 0
        Label that stands for "no class". Pass the network's ``n_classes``: the default 0 is an
        ordinary class.

    Returns
    -------
    Tensor
        Scalar loss, the mean over examples and coordinates.

    Examples
    --------
    >>> from generativeaikit.diffusion import ScoreMLP, linear_schedule
    >>> net, s = ScoreMLP(2, 16, depth=1, rng=0), linear_schedule(100)
    >>> loss = ddpm_loss(net, np.zeros((8, 2)), s, np.random.default_rng(0))
    >>> loss.shape
    ()
    """
    n = len(x0)
    t = rng.integers(1, schedule.T + 1, size=n)
    eps = rng.standard_normal(x0.shape)
    xt = q_sample(x0, t, schedule, eps)
    if y is not None and p_uncond > 0:
        y = np.where(rng.random(n) < p_uncond, null_class, y)
    pred = model(nn.Tensor(xt), t / schedule.T, y)
    out: nn.Tensor = ((pred - eps) ** 2).mean()
    return out


def model_eps(model: nn.Module, T: int, y: IntArray | int | None = None) -> EpsFn:
    """Wrap a trained network as a noise predictor ``eps(x_t, t)`` (no gradients).

    Parameters
    ----------
    model : Module
        Trained noise network.
    T : int
        Number of steps of the schedule the network was trained on, not of a respaced one.
    y : int or ndarray, optional
        Class to condition on: one for all examples, or shape ``(n,)``. Default: unconditional.

    Returns
    -------
    callable
        Noise predictor ``eps(x, t)``, with ``t`` an integer timestep.
    """

    def eps(x: FloatArray, t: int) -> FloatArray:
        labels = None if y is None else np.broadcast_to(np.asarray(y), (len(x),))
        with nn.no_grad():
            out: FloatArray = model(nn.Tensor(x), np.full(len(x), t / T), labels).data
        return out

    return eps


def reverse_variance(schedule: NoiseSchedule, variance: str | FloatArray = "beta") -> FloatArray:
    """The reverse-step variances ``sigma_t^2``, ``(T,)``.

    ``"beta"`` is the upper bound ``beta_t`` and ``"posterior"`` the lower bound
    ``beta~_t``: optimal for data ``N(0, I)`` and for a single point respectively (Ho et al.
    2020, section 3.2). An array is returned as is.

    Parameters
    ----------
    schedule : NoiseSchedule
        Forward process.
    variance : str or ndarray, default "beta"
        ``"beta"``, ``"posterior"`` or an array of shape ``(T,)``.

    Returns
    -------
    ndarray
        Variances for ``t = 1 .. T``, shape ``(T,)``.
    """
    if isinstance(variance, str):
        if variance == "beta":
            return schedule.betas
        if variance == "posterior":
            return schedule.posterior_variance()
        raise ValueError(f"variance must be 'beta', 'posterior' or an array, not {variance!r}")
    return np.asarray(variance, dtype=np.float64)


def ddpm_sample(
    eps_fn: EpsFn,
    shape: tuple[int, ...],
    schedule: NoiseSchedule,
    rng: np.random.Generator,
    variance: str | FloatArray = "beta",
    x_T: FloatArray | None = None,
    save_every: int = 0,
    clip: float | None = None,
) -> Samples:
    """Ancestral sampling ``x_{t-1} = mu_theta(x_t, t) + sigma_t z`` (Ho et al. 2020, alg. 2).

    ``mu_theta`` is the posterior mean at the predicted ``x0 = (x_t - sqrt(1 - abar) eps) /
    sqrt(abar)``, optionally clipped to ``[-clip, clip]``; on a respaced schedule the network
    sees the original timesteps. No noise is added at the last step.

    Parameters
    ----------
    eps_fn : callable
        Noise predictor ``eps(x_t, t)``, with ``t`` a timestep of the original process.
    shape : tuple of int
        Shape of the samples, ``(n, ...)``.
    schedule : NoiseSchedule
        Forward process to reverse, possibly respaced.
    rng : numpy.random.Generator
        Source of the starting point and of the noise added at each step.
    variance : str or ndarray, default "beta"
        Reverse variances: ``"beta"``, ``"posterior"`` or an array of shape ``(T,)``.
    x_T : ndarray, optional
        Starting point, of shape `shape`. Default: standard normal noise.
    save_every : int, default 0
        Steps between two saved states; 0 keeps only the start and the end.
    clip : float, optional
        Largest absolute value of the predicted ``x0``. Default: no clipping.

    Returns
    -------
    Samples
        Samples, saved states and number of network evaluations, ``T``.

    Examples
    --------
    >>> from generativeaikit.diffusion import GaussianMixture, linear_schedule, mixture_eps
    >>> s = linear_schedule(200, 1e-3, 0.05)
    >>> m = GaussianMixture(np.array([[3.0, 0.0]]), np.ones(1), 0.5)
    >>> out = ddpm_sample(mixture_eps(m, s), (2000, 2), s, np.random.default_rng(0))
    >>> np.round(out.x.mean(0), 1).tolist(), out.nfe
    ([3.0, 0.0], 200)
    """
    var = reverse_variance(schedule, variance)
    x = rng.standard_normal(shape) if x_T is None else np.array(x_T, dtype=np.float64)
    path = [x]
    ab = schedule.alpha_bars
    for t in range(schedule.T, 0, -1):
        eps = eps_fn(x, int(schedule.timesteps[t - 1]))
        x0 = (x - np.sqrt(1 - ab[t]) * eps) / np.sqrt(ab[t])
        if clip is not None:
            x0 = np.clip(x0, -clip, clip)
        x = schedule.posterior_mean(x0, x, t)
        if t > 1:
            x = x + np.sqrt(var[t - 1]) * rng.standard_normal(shape)
        if save_every and (t - 1) % save_every == 0:
            path.append(x)
    if path[-1] is not x:
        path.append(x)
    return Samples(x, np.stack(path), schedule.T)
