"""Distribution matching distillation: a one-step generator trained by two scores.

Time ``t`` is continuous in ``[0, 1]`` with the cosine schedule of
:func:`~generativeaikit.diffusion.systems.distill.cosine_alpha_sigma`.

References
----------
Yin, T. et al. (2024). One-step diffusion with distribution matching distillation. CVPR,
6613-6623. arXiv:2311.18828.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray
from generativeaikit.diffusion.systems.distill import XFn, cosine_alpha_sigma

__all__ = ["dmd_gradient", "dmd_loss", "x_loss"]


def x_loss(model: nn.Module, x0: FloatArray, rng: np.random.Generator) -> nn.Tensor:
    """Denoising loss ``E ||x_hat(z_t, t) - x_0||^2`` of a network that predicts clean data.

    Parameters
    ----------
    model : Module
        Network called as ``model(z, t)``.
    x0 : ndarray
        Clean data, shape ``(n, d)``.
    rng : numpy.random.Generator
        Source of the times, uniform in ``[0.02, 0.98]``, and the noise.

    Returns
    -------
    Tensor
        Scalar loss: summed over the coordinates, averaged over the examples.
    """
    t = rng.uniform(0.02, 0.98, len(x0))
    a, s = cosine_alpha_sigma(t)
    z = a[:, None] * x0 + s[:, None] * rng.standard_normal(x0.shape)
    out: nn.Tensor = ((model(nn.Tensor(z), t) - x0) ** 2).sum(axis=1).mean()
    return out


def dmd_gradient(
    x: FloatArray, real: XFn, fake: XFn, rng: np.random.Generator, levels: int = 16
) -> FloatArray:
    """Direction that moves generated points away from the data (Yin et al. 2024).

    ``grad_x KL(p_fake || p_real)`` is the difference of the scores ``s_fake - s_real`` of the
    noised points, which is ``alpha (x_fake - x_real) / sigma^2`` in terms of the two denoisers.
    With the paper's weight it is ``x_fake - x_real`` over the mean absolute ``x - x_real``.

    Parameters
    ----------
    x : ndarray
        Generated points, shape ``(n, d)``.
    real : callable
        Denoiser ``x_hat(z, t)`` of the data, the pretrained teacher.
    fake : callable
        Denoiser of the generator's current output.
    rng : numpy.random.Generator
        Source of the times, uniform in ``[0.02, 0.98]``, and the noise.
    levels : int, default 16
        Number of different times in the batch.

    Returns
    -------
    ndarray
        Gradient for each point, shape ``(n, d)``.
    """
    out = np.empty_like(x)
    for rows in np.array_split(np.arange(len(x)), levels):
        t = float(rng.uniform(0.02, 0.98))
        a, s = cosine_alpha_sigma(t)
        z = a * x[rows] + s * rng.standard_normal((len(rows), x.shape[1]))
        target = real(z, t)
        out[rows] = (fake(z, t) - target) / np.abs(x[rows] - target).mean()
    return out


def dmd_loss(x: nn.Tensor, gradient: FloatArray) -> nn.Tensor:
    """A scalar whose gradient with respect to ``x`` is ``gradient / n``.

    Parameters
    ----------
    x : Tensor
        Output of the generator, shape ``(n, d)``.
    gradient : ndarray
        Direction from :func:`dmd_gradient`, held constant, shape ``(n, d)``.

    Returns
    -------
    Tensor
        Scalar to backpropagate; its value has no meaning.

    Examples
    --------
    >>> x = nn.Tensor(np.zeros((2, 1)), requires_grad=True)
    >>> dmd_loss(x, np.array([[1.0], [3.0]])).backward()
    >>> x.grad.tolist()
    [[0.5], [1.5]]
    """
    out: nn.Tensor = (x * gradient).sum() / len(gradient)
    return out
