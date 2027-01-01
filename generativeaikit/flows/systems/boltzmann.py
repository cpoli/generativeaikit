"""Boltzmann generators (Noé, Olsson, Köhler and Wu 2019) on a 2D double well.

A flow ``q`` trained on configurations from *one* metastable state, plus the energy
``u`` through the reverse KL divergence, learns to produce configurations of every
state in one shot. Because ``q`` has an exact density, each sample carries an
importance weight ``w = exp(-u(x)) / q(x)``; reweighting removes the flow's bias and
gives free-energy differences ``Delta F = -log(Z_B / Z_A)`` without simulating the
barrier crossing. The thermodynamics (``exp(-u / kT)``, free energies, Langevin
sampling) is physicskit's ``statphys`` package; here ``kT = 1`` and the double well
is separable, so the exact answer is a 1D integral.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.flows.core.base import (
    BoltzmannResult,
    FitResult,
    Flow,
    log_prob,
    standard_normal_log_prob,
)
from generativeaikit.flows.systems.energies import DOUBLE_WELL
from generativeaikit.flows.systems.training import reverse_kl_loss

__all__ = ["double_well_free_energy", "fit_boltzmann", "reweight", "well_samples"]

Energy = Callable[[nn.Tensor], nn.Tensor]
SIDES = ("left", "right", "both")


def _x1_grid(lim: float, n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    a, b, c = DOUBLE_WELL["a"], DOUBLE_WELL["b"], DOUBLE_WELL["c"]
    x = np.linspace(-lim, lim, n)
    u = 0.25 * a * x**4 - 0.5 * b * x**2 + c * x
    return x, np.exp(-(u - np.min(u)))


def double_well_free_energy(lim: float = 6.0, n: int = 20001) -> float:
    """The exact ``F_right - F_left = -log(Z_{x_1 > 0} / Z_{x_1 < 0})`` of the default well.

    The ``x_2`` factor cancels, so the ratio is two 1D integrals of
    ``exp(-u(x_1))``, here by a Riemann sum on ``n`` points of ``[-lim, lim]``.

    Parameters
    ----------
    lim : float
        Half-width of the integration interval.
    n : int
        Number of grid points.

    Returns
    -------
    float
        The free-energy difference in units of ``kT``; positive when the left well is the
        more probable one.

    Examples
    --------
    >>> round(double_well_free_energy(), 4)
    1.8625
    """
    x, p = _x1_grid(lim, n)
    right = np.where(x > 0, p, 0.0)
    left = np.where(x < 0, p, 0.0)
    return -math.log(float(right.sum()) / float(left.sum()))  # uniform grid: dx cancels


def well_samples(
    n: int, side: str = "left", seed: int | np.random.Generator = 0
) -> npt.NDArray[np.float64]:
    """Exact samples of the default double-well Boltzmann density, optionally one well.

    ``x_1`` is drawn by inverse-CDF sampling on a fine grid, restricted to
    ``x_1 < 0`` (``"left"``), ``x_1 > 0`` (``"right"``) or neither (``"both"``);
    ``x_2`` is ``N(0, 1 / d)``. This stands in for the molecular dynamics run that
    would produce the training data of a real Boltzmann generator.

    Parameters
    ----------
    n : int
        Number of samples.
    side : {"left", "right", "both"}
        The well to sample, or the whole density.
    seed : int or Generator
        Random seed or generator.

    Returns
    -------
    numpy.ndarray
        ``(n, 2)`` independent configurations.

    Raises
    ------
    ValueError
        An unknown ``side``.

    Examples
    --------
    >>> x = well_samples(1000, "left", seed=0)
    >>> x.shape, bool((x[:, 0] < 0).all())
    ((1000, 2), True)
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, not {side!r}")
    gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    x, p = _x1_grid(6.0, 20001)
    if side != "both":
        p = np.where((x < 0) if side == "left" else (x > 0), p, 0.0)
    cdf = np.cumsum(p)
    cdf /= cdf[-1]
    x1 = np.interp(gen.uniform(size=n), cdf, x)
    x2 = gen.normal(0.0, 1.0 / math.sqrt(DOUBLE_WELL["d"]), size=n)
    return np.stack([x1, x2], axis=1)


def fit_boltzmann(
    flow: Flow,
    energy: Energy,
    data: npt.ArrayLike,
    steps: int = 500,
    batch: int = 128,
    w_ml: float = 1.0,
    w_kl: float = 1.0,
    lr: float = 5e-3,
    seed: int = 0,
) -> FitResult:
    """Train a Boltzmann generator on ``w_ml * NLL(data) + w_kl * KL(q || exp(-u) / Z)``.

    The maximum-likelihood term anchors the flow on the sampled state; the
    reverse-KL term uses the energy to spread mass into states never sampled.

    Parameters
    ----------
    flow : Flow
        The generator, trained in place.
    energy : callable
        ``u(x)`` on an ``(n, 2)`` :class:`~generativeaikit.neural.Tensor`.
    data : array_like
        ``(n, 2)`` configurations, typically from one well.
    steps, batch : int
        Adam steps and minibatch size (of data and of noise).
    w_ml, w_kl : float
        Weights of the two terms.
    lr : float
        Learning rate.
    seed : int
        Minibatch and noise seed.

    Returns
    -------
    FitResult
        The combined loss at every step.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> f = flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8]))
    >>> r = fit_boltzmann(f, flows.double_well_energy, well_samples(64), steps=20, batch=32)
    >>> bool(r.losses[-1] < r.losses[0])
    True
    """
    X = np.asarray(data, dtype=np.float64)
    gen = np.random.default_rng(seed)
    opt = nn.Adam(flow.parameters(), lr=lr)
    losses = np.empty(steps)
    start = time.perf_counter()
    for i in range(steps):
        xb = X[gen.integers(0, len(X), size=min(batch, len(X)))]
        z = gen.normal(size=(batch, flow.dim))
        loss = log_prob(flow, xb).mean() * -w_ml + reverse_kl_loss(flow, energy, z) * w_kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[i] = loss.item()
    return FitResult(losses=losses, seconds=time.perf_counter() - start)


def reweight(flow: Flow, energy: Energy, n: int = 2000, seed: int = 0) -> BoltzmannResult:
    """Sample a Boltzmann generator and attach importance weights ``exp(-u) / q``.

    Parameters
    ----------
    flow : Flow
        The trained generator.
    energy : callable
        ``u(x)``.
    n : int
        Number of samples.
    seed : int
        Noise seed.

    Returns
    -------
    BoltzmannResult
        Samples, log weights, the Kish effective sample size
        ``(sum w)^2 / (n sum w^2)``, the reweighted ``F_right - F_left`` and the raw
        fraction of samples in the right well.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> r = reweight(flows.Scaling(2), flows.double_well_energy, n=4000)
    >>> 0 < r.ess < 1, abs(r.free_energy - double_well_free_energy()) < 0.5
    (True, True)
    """
    z = np.random.default_rng(seed).normal(size=(n, flow.dim))
    with nn.no_grad():
        zt = nn.Tensor(z)
        x, ld = flow.inverse_and_log_det(zt)
        log_q = (standard_normal_log_prob(zt) - ld).data
        u = energy(x).data
    log_w = -u - log_q
    w = np.exp(log_w - log_w.max())
    right = x.data[:, 0] > 0
    return BoltzmannResult(
        samples=np.asarray(x.data),
        log_weights=np.asarray(log_w),
        ess=float(w.sum() ** 2 / (n * (w**2).sum())),
        free_energy=float(-math.log(w[right].sum() / w[~right].sum())),
        right_fraction=float(right.mean()),
    )
