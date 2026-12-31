"""Progressive distillation: a student matches two teacher DDIM steps with one of its own.

Time ``t`` is continuous in ``[0, 1]`` with the cosine schedule ``alpha = cos(pi t / 2)``,
``sigma = sin(pi t / 2)``, and the networks predict ``x`` directly.

References
----------
Salimans, T. & Ho, J. (2022). Progressive distillation for fast sampling of diffusion
models. ICLR. arXiv:2202.00512.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, Samples

XFn = Callable[[FloatArray, float], FloatArray]
"""A clean-data predictor ``x_hat(z, t)``, ``t`` a continuous time in ``[0, 1]``."""

__all__ = [
    "XFn",
    "cosine_alpha_sigma",
    "ddim_step",
    "denoiser_sample",
    "distillation_loss",
    "distillation_target",
    "model_x",
]


def cosine_alpha_sigma(t: FloatArray | float) -> tuple[FloatArray, FloatArray]:
    """``(cos(pi t / 2), sin(pi t / 2))``: a variance-preserving schedule on ``[0, 1]``.

    Parameters
    ----------
    t : float or ndarray
        Time in ``[0, 1]``: 0 is clean data and 1 is pure noise.

    Returns
    -------
    alpha : ndarray
        Factor of the clean data, same shape as `t`.
    sigma : ndarray
        Standard deviation of the noise, same shape as `t`.
    """
    tt = np.asarray(t, dtype=np.float64)
    return np.cos(np.pi * tt / 2), np.sin(np.pi * tt / 2)


def ddim_step(x_hat: FloatArray, z: FloatArray, t: float, s: float) -> FloatArray:
    """Deterministic DDIM from ``t`` to ``s < t``: ``z_s = a_s x + s_s (z_t - a_t x) / s_t``.

    Parameters
    ----------
    x_hat : ndarray
        Predicted clean data at time `t`, shape ``(n, d)``.
    z : ndarray
        Noised data at time `t`, shape ``(n, d)``.
    t : float
        Current time, in ``(0, 1]``.
    s : float
        Time to step to, in ``[0, t)``.

    Returns
    -------
    ndarray
        Noised data at time `s`, shape ``(n, d)``.
    """
    a_t, s_t = cosine_alpha_sigma(t)
    a_s, s_s = cosine_alpha_sigma(s)
    out: FloatArray = a_s * x_hat + s_s * (z - a_t * x_hat) / s_t
    return out


def distillation_target(
    z: FloatArray, t: FloatArray | float, z2: FloatArray, t2: FloatArray | float
) -> FloatArray:
    """The ``x~`` for which one DDIM step from ``(z, t)`` lands on ``(z2, t2)`` (algorithm 2).

    ``x~ = (z2 - (s2 / s) z) / (a2 - (s2 / s) a)``.

    Parameters
    ----------
    z : ndarray
        Noised data at time `t`, shape ``(n, d)``.
    t : float or ndarray
        Starting time, one for all rows or shape ``(n,)``.
    z2 : ndarray
        Point the teacher reaches at time `t2`, shape ``(n, d)``.
    t2 : float or ndarray
        Arrival time, below `t`, with the same shape as `t`.

    Returns
    -------
    ndarray
        Clean-data prediction the student should make at `t`, shape ``(n, d)``.

    Examples
    --------
    >>> z, z2 = np.array([[0.3, -1.0]]), np.array([[0.5, 0.2]])
    >>> x = distillation_target(z, 0.8, z2, 0.4)
    >>> bool(np.allclose(ddim_step(x, z, 0.8, 0.4), z2))
    True
    """
    a, s = cosine_alpha_sigma(t)
    a2, s2 = cosine_alpha_sigma(t2)
    r = np.asarray(s2 / s)
    if r.ndim:
        r, a, a2 = r[:, None], np.asarray(a)[:, None], np.asarray(a2)[:, None]
    out: FloatArray = (z2 - r * z) / (a2 - r * a)
    return out


def distillation_loss(
    student: nn.Module, teacher: XFn, x: FloatArray, steps: int, rng: np.random.Generator
) -> nn.Tensor:
    """``max(SNR_t, 1) ||x_student(z_t) - x~||^2`` at ``t = i / steps`` (algorithm 2).

    The teacher takes two DDIM steps of ``1 / (2 steps)``; the student, run with ``steps``
    steps, learns to cover both in one. Truncated SNR weighting keeps ``t = 1`` trainable.

    Parameters
    ----------
    student : Module
        Network called as ``student(z, t)``, predicting the clean data.
    teacher : callable
        Clean-data predictor ``x_hat(z, t)``, from :func:`model_x` or an exact one.
    x : ndarray
        Batch of clean data, shape ``(n, d)``.
    steps : int
        Number of sampling steps of the student; the teacher takes twice as many.
    rng : numpy.random.Generator
        Source of the times and the noise.

    Returns
    -------
    Tensor
        Scalar loss: summed over the coordinates, averaged over the examples.
    """
    n = len(x)
    i = rng.integers(1, steps + 1, size=n)
    t = i / steps
    a, s = cosine_alpha_sigma(t)
    z = a[:, None] * x + s[:, None] * rng.standard_normal(x.shape)
    h = 0.5 / steps
    z2 = np.empty_like(z)
    for k in np.unique(i).tolist():
        tk, rows = k / steps, i == k
        z1 = ddim_step(teacher(z[rows], tk), z[rows], tk, tk - h)
        z2[rows] = ddim_step(teacher(z1, tk - h), z1, tk - h, tk - 2 * h)
    target = distillation_target(z, t, z2, t - 2 * h)
    w = np.maximum(a**2 / s**2, 1.0)
    pred = student(nn.Tensor(z), t)
    out: nn.Tensor = (((pred - target) ** 2).sum(axis=1) * w).mean()
    return out


def model_x(model: nn.Module) -> XFn:
    """Wrap an ``x``-predicting network as ``x_hat(z, t)`` (no gradients).

    Parameters
    ----------
    model : Module
        Trained network, called as ``model(z, t)``.

    Returns
    -------
    callable
        Predictor ``x_hat(z, t)``: points ``(n, d)`` and one time in ``[0, 1]`` in, ``(n, d)`` out.
    """

    def x_hat(z: FloatArray, t: float) -> FloatArray:
        with nn.no_grad():
            out: FloatArray = model(nn.Tensor(z), np.full(len(z), t)).data
        return out

    return x_hat


def denoiser_sample(x_fn: XFn, z: FloatArray, steps: int) -> Samples:
    """Deterministic DDIM with ``steps`` equal steps from ``t = 1`` (``z ~ N(0, I)``) to 0.

    Parameters
    ----------
    x_fn : callable
        Clean-data predictor ``x_hat(z, t)``.
    z : ndarray
        Starting noise, standard normal, shape ``(n, d)``.
    steps : int
        Number of equal time steps.

    Returns
    -------
    Samples
        Samples, the state after every step and the number of evaluations, `steps`.

    Examples
    --------
    >>> from generativeaikit.diffusion import GaussianMixture
    >>> m = GaussianMixture(np.array([[1.0, -1.0]]), np.ones(1), 0.3)
    >>> teacher = lambda z, t: m.denoise(z, *map(float, cosine_alpha_sigma(t)))
    >>> out = denoiser_sample(teacher, np.random.default_rng(0).standard_normal((2000, 2)), 8)
    >>> np.round(out.x.mean(0), 1).tolist(), out.nfe
    ([1.0, -1.0], 8)
    """
    x = np.array(z, dtype=np.float64)
    path = [x]
    for i in range(steps, 0, -1):
        t, s = i / steps, (i - 1) / steps
        x = ddim_step(x_fn(x, t), x, t, s)
        path.append(x)
    return Samples(x, np.stack(path), steps)
