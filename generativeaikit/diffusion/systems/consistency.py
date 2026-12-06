"""Consistency models: one network maps any point of a PF-ODE trajectory to its origin.

References
----------
Song, Y., Dhariwal, P., Chen, M. & Sutskever, I. (2023). Consistency models. ICML.
arXiv:2303.01469.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, Samples
from generativeaikit.diffusion.systems.edm import DenoiseFn, edm_precondition

ConsistencyFn = Callable[[FloatArray, float], FloatArray]

__all__ = [
    "ConsistencyFn",
    "consistency_coeffs",
    "consistency_fn",
    "consistency_forward",
    "consistency_loss",
    "consistency_sample",
    "ema_update",
]


def consistency_coeffs(
    sigma: FloatArray | float, sigma_data: float = 0.5, sigma_min: float = 0.002
) -> tuple[FloatArray, FloatArray]:
    """``c_skip = sd^2 / ((s - smin)^2 + sd^2)``, ``c_out = (s - smin) sd / sqrt(sd^2 + s^2)``.

    Appendix C of Song et al. (2023): ``c_skip(smin) = 1`` and ``c_out(smin) = 0``, so the
    boundary condition ``f(x, smin) = x`` holds for every network.

    Examples
    --------
    >>> [float(c) for c in consistency_coeffs(0.002)]
    [1.0, 0.0]
    """
    s = np.asarray(sigma, dtype=np.float64)
    c_skip = sigma_data**2 / ((s - sigma_min) ** 2 + sigma_data**2)
    c_out = (s - sigma_min) * sigma_data / np.sqrt(sigma_data**2 + s**2)
    return c_skip, c_out


def consistency_forward(
    model: nn.Module,
    x: FloatArray,
    sigma: FloatArray,
    sigma_data: float = 0.5,
    sigma_min: float = 0.002,
) -> nn.Tensor:
    """``f(x, sigma) = c_skip x + c_out F(c_in x, c_noise)`` per row, with gradients."""
    c_skip, c_out = consistency_coeffs(sigma, sigma_data, sigma_min)
    c = edm_precondition(sigma, sigma_data)
    F = model(nn.Tensor(c.c_in[:, None] * x), c.c_noise)
    out: nn.Tensor = F * c_out[:, None] + c_skip[:, None] * x
    return out


def consistency_fn(
    model: nn.Module, sigma_data: float = 0.5, sigma_min: float = 0.002
) -> ConsistencyFn:
    """Wrap a consistency network as ``f(x, sigma)`` (no gradients)."""

    def f(x: FloatArray, sigma: float) -> FloatArray:
        with nn.no_grad():
            out: FloatArray = consistency_forward(
                model, x, np.full(len(x), sigma), sigma_data, sigma_min
            ).data
        return out

    return f


def consistency_loss(
    model: nn.Module,
    target: nn.Module,
    teacher: DenoiseFn,
    x: FloatArray,
    sigmas: FloatArray,
    rng: np.random.Generator,
    sigma_data: float = 0.5,
) -> nn.Tensor:
    """Consistency distillation ``||f(x_{n+1}, s_{n+1}) - f^-(x^_n, s_n)||^2`` (algorithm 2).

    ``sigmas`` ascend from ``sigma_min``. ``x^_n`` is one Euler step of the PF-ODE with the
    ``teacher`` denoiser, and ``f^-`` is the EMA ``target`` network, without gradients.
    """
    n = rng.integers(0, len(sigmas) - 1, size=len(x))
    s_hi, s_lo = sigmas[n + 1], sigmas[n]
    x_hi = x + s_hi[:, None] * rng.standard_normal(x.shape)
    x_lo = np.empty_like(x_hi)
    for k in np.unique(n):
        rows = n == k
        d = (x_hi[rows] - teacher(x_hi[rows], float(sigmas[k + 1]))) / sigmas[k + 1]
        x_lo[rows] = x_hi[rows] + (sigmas[k] - sigmas[k + 1]) * d
    smin = float(sigmas[0])
    with nn.no_grad():
        goal = consistency_forward(target, x_lo, s_lo, sigma_data, smin).data
    pred = consistency_forward(model, x_hi, s_hi, sigma_data, smin)
    out: nn.Tensor = ((pred - goal) ** 2).sum(axis=1).mean()
    return out


def ema_update(target: nn.Module, online: nn.Module, mu: float) -> None:
    """``theta^- <- mu theta^- + (1 - mu) theta``, in place.

    Examples
    --------
    >>> from generativeaikit.diffusion import ScoreMLP
    >>> a, b = ScoreMLP(1, 4, depth=1, rng=0), ScoreMLP(1, 4, depth=1, rng=1)
    >>> ema_update(a, b, 0.0)
    >>> all(np.allclose(p.data, q.data) for p, q in zip(a.parameters(), b.parameters()))
    True
    """
    for p, q in zip(target.parameters(), online.parameters(), strict=True):
        p.data[...] = mu * p.data + (1 - mu) * q.data


def consistency_sample(
    f: ConsistencyFn,
    z: FloatArray,
    sigmas: FloatArray,
    rng: np.random.Generator,
    sigma_min: float = 0.002,
) -> Samples:
    """Multistep consistency sampling (algorithm 1) over descending ``sigmas``.

    ``x = f(sigmas[0] z, sigmas[0])``; each later level re-noises to ``sigma`` and maps back.
    One level is one-step generation.
    """
    x = f(sigmas[0] * np.asarray(z, dtype=np.float64), float(sigmas[0]))
    path = [x]
    for s in sigmas[1:]:
        noisy = x + np.sqrt(s**2 - sigma_min**2) * rng.standard_normal(x.shape)
        x = f(noisy, float(s))
        path.append(x)
    return Samples(x, np.stack(path), len(sigmas))
