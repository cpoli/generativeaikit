"""EDM: preconditioning, the Karras noise levels and a second-order (Heun) sampler.

References
----------
Karras, T., Aittala, M., Aila, T. & Laine, S. (2022). Elucidating the design space of
diffusion-based generative models. NeurIPS. arXiv:2206.00364.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, Preconditioning, Samples

DenoiseFn = Callable[[FloatArray, float], FloatArray]
"""A denoiser ``D(x, sigma)``, the expected clean data given ``x`` at noise level ``sigma``."""

__all__ = [
    "DenoiseFn",
    "edm_denoiser",
    "edm_loss",
    "edm_precondition",
    "edm_sample",
    "karras_sigmas",
]


def karras_sigmas(
    n: int, sigma_min: float = 0.002, sigma_max: float = 80.0, rho: float = 7.0
) -> FloatArray:
    """``sigma_i = (smax^(1/rho) + i/(n-1) (smin^(1/rho) - smax^(1/rho)))^rho`` and a final 0.

    Karras et al. (2022, eq. 5): ``rho = 7`` spends more steps at low noise.

    Parameters
    ----------
    n : int
        Number of positive noise levels.
    sigma_min : float, default 0.002
        Smallest positive noise level.
    sigma_max : float, default 80.0
        Largest noise level.
    rho : float, default 7.0
        Curvature of the spacing: 1 is uniform, and larger values put more levels at low noise.

    Returns
    -------
    ndarray
        Decreasing noise levels ending with 0, shape ``(n + 1,)``.

    Examples
    --------
    >>> karras_sigmas(3, 0.01, 1.0).round(4).tolist()
    [1.0, 0.1451, 0.01, 0.0]
    """
    ramp = np.linspace(0, 1, n)
    s = (sigma_max ** (1 / rho) + ramp * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    out: FloatArray = np.append(s, 0.0)
    return out


def edm_precondition(sigma: FloatArray | float, sigma_data: float = 0.5) -> Preconditioning:
    """Table 1 of Karras et al. (2022): unit-variance input and target for ``F``.

    Parameters
    ----------
    sigma : float or ndarray
        Noise level, positive.
    sigma_data : float, default 0.5
        Standard deviation of the clean data.

    Returns
    -------
    Preconditioning
        The four coefficients, each with the shape of `sigma`.

    Examples
    --------
    >>> c = edm_precondition(0.5, 0.5)
    >>> round(float(c.c_skip), 4), round(float(c.c_out), 4)
    (0.5, 0.3536)
    """
    s = np.asarray(sigma, dtype=np.float64)
    r = np.sqrt(s**2 + sigma_data**2)
    return Preconditioning(sigma_data**2 / r**2, s * sigma_data / r, 1 / r, np.log(s) / 4)


def edm_loss(
    model: nn.Module,
    x: FloatArray,
    rng: np.random.Generator,
    sigma_data: float = 0.5,
    p_mean: float = -1.2,
    p_std: float = 1.2,
) -> nn.Tensor:
    """``E ||F(c_in (x + n), c_noise) - (x - c_skip (x + n)) / c_out||^2`` (eq. 8).

    ``ln sigma ~ N(p_mean, p_std^2)``; the weight ``lambda = 1 / c_out^2`` makes the
    effective loss on ``F`` unweighted.

    Parameters
    ----------
    model : Module
        Network ``F`` called as ``model(c_in * y, c_noise)``, returning ``(n, d)``.
    x : ndarray
        Batch of clean data, shape ``(n, d)``.
    rng : numpy.random.Generator
        Source of the noise levels and the noise.
    sigma_data : float, default 0.5
        Standard deviation of the clean data.
    p_mean : float, default -1.2
        Mean of ``ln sigma``.
    p_std : float, default 1.2
        Standard deviation of ``ln sigma``.

    Returns
    -------
    Tensor
        Scalar loss: summed over the coordinates, averaged over the examples.

    Examples
    --------
    >>> from generativeaikit.diffusion import ScoreMLP
    >>> edm_loss(ScoreMLP(2, 16, depth=1, rng=0), np.zeros((8, 2)), np.random.default_rng(0)).shape
    ()
    """
    sigma = np.exp(p_mean + p_std * rng.standard_normal(len(x)))
    c = edm_precondition(sigma, sigma_data)
    y = x + sigma[:, None] * rng.standard_normal(x.shape)
    F = model(nn.Tensor(c.c_in[:, None] * y), c.c_noise)
    target = (x - c.c_skip[:, None] * y) / c.c_out[:, None]
    out: nn.Tensor = ((F - target) ** 2).sum(axis=1).mean()
    return out


def edm_denoiser(model: nn.Module, sigma_data: float = 0.5) -> DenoiseFn:
    """Wrap an :func:`edm_loss`-trained ``F`` as ``D(x, sigma)`` (no gradients).

    Parameters
    ----------
    model : Module
        Trained network ``F``.
    sigma_data : float, default 0.5
        Standard deviation of the clean data, as in training.

    Returns
    -------
    callable
        Denoiser ``D(x, sigma)``: noised points ``(n, d)`` and one noise level in, estimated clean
        points ``(n, d)`` out.
    """

    def denoise(x: FloatArray, sigma: float) -> FloatArray:
        c = edm_precondition(sigma, sigma_data)
        with nn.no_grad():
            F = model(nn.Tensor(c.c_in * x), np.full(len(x), c.c_noise)).data
        out: FloatArray = c.c_skip * x + c.c_out * F
        return out

    return denoise


def edm_sample(
    denoise_fn: DenoiseFn, x: FloatArray, sigmas: FloatArray, solver: str = "heun"
) -> Samples:
    """Solve ``dx/dsigma = (x - D(x, sigma)) / sigma`` from ``sigmas[0]`` to 0 (algorithm 1).

    ``x`` is the starting state at ``sigmas[0]``. ``"heun"`` adds Heun's correction on
    every step but the last; ``"euler"`` is first order.

    Parameters
    ----------
    denoise_fn : callable
        Denoiser ``D(x, sigma)``, from :func:`edm_denoiser` or an exact one.
    x : ndarray
        Starting points, shape ``(n, d)``, normal with standard deviation ``sigmas[0]``.
    sigmas : ndarray
        Decreasing noise levels ending with 0, such as those of :func:`karras_sigmas`.
    solver : str, default "heun"
        ``"heun"`` (second order) or ``"euler"`` (first order).

    Returns
    -------
    Samples
        Samples, the state at every noise level and the number of denoiser evaluations: ``2 n - 1``
        for Heun and ``n`` for Euler, with ``n`` positive levels.

    Examples
    --------
    >>> from generativeaikit.diffusion import GaussianMixture
    >>> m = GaussianMixture(np.array([[2.0]]), np.ones(1), 0.5)
    >>> D = lambda x, s: m.denoise(x, 1.0, s)
    >>> x = 20.0 * np.random.default_rng(0).standard_normal((4000, 1))
    >>> out = edm_sample(D, x, karras_sigmas(18, 0.002, 20.0))
    >>> bool(np.isclose(out.x.mean(), 2, rtol=1e-6, atol=0.1)), out.nfe
    (True, 35)
    >>> bool(np.isclose(out.x.std(), 0.5, rtol=1e-6, atol=0.05))
    True
    """
    if solver not in ("heun", "euler"):
        raise ValueError(f"solver must be 'heun' or 'euler', not {solver!r}")
    x = np.array(x, dtype=np.float64)
    path, nfe = [x], 0
    for s, s_next in zip(sigmas[:-1], sigmas[1:], strict=True):
        d = (x - denoise_fn(x, float(s))) / s
        nfe += 1
        x_next = x + (s_next - s) * d
        if solver == "heun" and s_next > 0:
            d2 = (x_next - denoise_fn(x_next, float(s_next))) / s_next
            nfe += 1
            x_next = x + (s_next - s) * (d + d2) / 2
        x = x_next
        path.append(x)
    return Samples(x, np.stack(path), nfe)
