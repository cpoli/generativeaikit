"""Guidance: steering a diffusion sampler toward a class, with or without a classifier.

References
----------
Dhariwal, P. & Nichol, A. (2021). Diffusion models beat GANs on image synthesis. NeurIPS.
arXiv:2105.05233.
Ho, J. & Salimans, T. (2022). Classifier-free diffusion guidance. NeurIPS workshop.
arXiv:2207.12598.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, GaussianMixture, IntArray, NoiseSchedule
from generativeaikit.diffusion.systems.schedules import EpsFn, q_sample

GradFn = Callable[[FloatArray, int], FloatArray]
"""A classifier gradient ``grad log p(y | x_t)`` as a function of ``(x_t, t)``."""

__all__ = [
    "GradFn",
    "cfg_eps",
    "classifier_grad",
    "classifier_guided_eps",
    "classifier_loss",
    "exact_classifier_grad",
]


def _alpha_bar_lookup(schedule: NoiseSchedule) -> dict[int, float]:
    """``abar`` keyed by original timestep (a respaced schedule keeps a subset)."""
    return dict(zip(schedule.timesteps.tolist(), schedule.alpha_bars[1:].tolist(), strict=True))


def classifier_guided_eps(
    eps_fn: EpsFn, grad_fn: GradFn, scale: float, schedule: NoiseSchedule
) -> EpsFn:
    """``eps~ = eps - s sqrt(1 - abar_t) grad log p(y | x_t)`` (Dhariwal & Nichol 2021, alg. 2).

    The score of ``p(x_t) p(y | x_t)^s`` is ``-eps / sqrt(1 - abar) + s grad log p(y | x_t)``.
    ``t`` is an original timestep, as passed by the samplers on a respaced schedule.

    Parameters
    ----------
    eps_fn : callable
        Unconditional noise predictor ``eps(x_t, t)``.
    grad_fn : callable
        Gradient ``grad log p(y | x_t)`` as a function of ``(x_t, t)``, from :func:`classifier_grad`
        or :func:`exact_classifier_grad`.
    scale : float
        Guidance scale ``s``: 0 is unguided, 1 is the exact conditional, and above 1 trades
        diversity for fidelity to the class.
    schedule : NoiseSchedule
        Forward process used for sampling. It must contain every timestep the sampler visits.

    Returns
    -------
    callable
        Guided noise predictor ``eps(x_t, t)``, to pass to a sampler.
    """
    ab = _alpha_bar_lookup(schedule)

    def eps(x: FloatArray, t: int) -> FloatArray:
        out: FloatArray = eps_fn(x, t) - scale * np.sqrt(1 - ab[t]) * grad_fn(x, t)
        return out

    return eps


def exact_classifier_grad(mixture: GaussianMixture, schedule: NoiseSchedule, y: int) -> GradFn:
    """``grad log p(y | x_t)`` for a mixture whose components are the classes.

    ``log p(y | x_t) = log p(x_t | y) + log pi_y - log p(x_t)``, so the gradient is the
    component score minus the mixture score of the noised mixture.

    Parameters
    ----------
    mixture : GaussianMixture
        Distribution of the clean data, one component per class.
    schedule : NoiseSchedule
        Forward process, containing every timestep the sampler visits.
    y : int
        Class to steer toward, an index into the components.

    Returns
    -------
    callable
        Gradient as a function of ``(x_t, t)``, same shape as ``x_t``.

    Examples
    --------
    >>> from generativeaikit.diffusion import linear_schedule
    >>> m = GaussianMixture(np.array([[-2.0], [2.0]]), np.ones(2), 0.5)
    >>> g = exact_classifier_grad(m, linear_schedule(100), 1)
    >>> bool(g(np.zeros((1, 1)), 1)[0, 0] > 0)
    True
    """
    ab = _alpha_bar_lookup(schedule)

    def grad(x: FloatArray, t: int) -> FloatArray:
        noised = mixture.noised(np.sqrt(ab[t]), np.sqrt(1 - ab[t]))
        out: FloatArray = noised.component_score(x, y) - noised.score(x)
        return out

    return grad


def classifier_loss(
    model: nn.Module, x0: FloatArray, y: IntArray, schedule: NoiseSchedule, rng: np.random.Generator
) -> nn.Tensor:
    """Cross-entropy of a noisy classifier ``p_phi(y | x_t, t)`` on forward samples ``x_t``.

    Parameters
    ----------
    model : Module
        Classifier called as ``model(x_t, t / T)``, returning logits ``(n, classes)``.
    x0 : ndarray
        Batch of clean data, shape ``(n, ...)``.
    y : ndarray
        Class of each example, integers, shape ``(n,)``.
    schedule : NoiseSchedule
        Forward process.
    rng : numpy.random.Generator
        Source of the timesteps and the noise.

    Returns
    -------
    Tensor
        Scalar mean cross-entropy, in nats.
    """
    t = rng.integers(1, schedule.T + 1, size=len(x0))
    xt = q_sample(x0, t, schedule, rng.standard_normal(x0.shape))
    out: nn.Tensor = nn.cross_entropy(model(nn.Tensor(xt), t / schedule.T), y)
    return out


def classifier_grad(model: nn.Module, T: int, y: int) -> GradFn:
    """``grad_x log p_phi(y | x, t)`` of a trained noisy classifier, by backpropagation.

    Parameters
    ----------
    model : Module
        Classifier trained with :func:`classifier_loss`.
    T : int
        Number of steps of the schedule the classifier was trained on.
    y : int
        Class to steer toward.

    Returns
    -------
    callable
        Gradient as a function of ``(x_t, t)``, same shape as ``x_t``.
    """

    def grad(x: FloatArray, t: int) -> FloatArray:
        xt = nn.Tensor(x, requires_grad=True)
        logp = nn.log_softmax(model(xt, np.full(len(x), t / T)))
        logp[:, y].sum().backward()
        assert xt.grad is not None
        out: FloatArray = np.asarray(xt.grad, dtype=np.float64)
        return out

    return grad


def cfg_eps(eps_cond: EpsFn, eps_uncond: EpsFn, w: float) -> EpsFn:
    """Classifier-free guidance ``(1 + w) eps(x, y) - w eps(x)`` (Ho & Salimans 2022, eq. 6).

    ``w = 0`` is the conditional model; the implicit classifier is ``p(x | y) / p(x)``.

    Parameters
    ----------
    eps_cond : callable
        Noise predictor ``eps(x_t, t)`` conditioned on the class.
    eps_uncond : callable
        Unconditional noise predictor ``eps(x_t, t)``.
    w : float
        Guidance weight: -1 is the unconditional model, 0 the conditional one, and above 0 trades
        diversity for fidelity to the class.

    Returns
    -------
    callable
        Guided noise predictor ``eps(x_t, t)``, to pass to a sampler.

    Examples
    --------
    >>> e = cfg_eps(lambda x, t: x + 1, lambda x, t: x, 2.0)
    >>> e(np.zeros(2), 5).tolist()
    [3.0, 3.0]
    """

    def eps(x: FloatArray, t: int) -> FloatArray:
        out: FloatArray = (1 + w) * eps_cond(x, t) - w * eps_uncond(x, t)
        return out

    return eps
