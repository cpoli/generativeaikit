"""Simulation-free training of continuous flows: flow matching (Lipman, Chen, Ben-Hamu,
Nickel and Le 2022), rectified flow (Liu, Gong and Liu 2022), stochastic interpolants
(Albergo and Vanden-Eijnden 2022), minibatch optimal-transport conditional flow
matching (Tong et al. 2023) and logit-normal time sampling (Esser et al. 2024).

Instead of maximizing likelihood through an ODE solver, pick a path ``x_t`` from noise
``x_0`` to data ``x_1`` and regress a field on its velocity:
``min_v E ||v(x_t, t) - d x_t / dt||^2``. The minimizer is the marginal velocity, whose
ODE carries the noise distribution to the data distribution. The interpolants differ
in their paths and in how ``x_0`` and ``x_1`` are paired; straighter learned flows need
fewer solver steps, which :func:`steps_report` measures.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.flows.core.base import MatchingResult, StepsReport
from generativeaikit.flows.systems.continuous import rk4
from generativeaikit.flows.systems.networks import TanhMLP
from generativeaikit.flows.utils import linear_assignment

__all__ = [
    "MATCHING_METHODS",
    "TIME_DISTRIBUTIONS",
    "fit_matching",
    "integrate",
    "matching_targets",
    "ot_pairing",
    "reflow_pairs",
    "sample_times",
    "steps_report",
]

Array = npt.NDArray[np.float64]

MATCHING_METHODS = ("fm", "rectified", "trig", "otcfm")
"""The interpolants, in order Lipman's ``sigma_min`` path, the straight line, the trigonometric
stochastic interpolant and the straight line with minibatch optimal-transport pairs."""

TIME_DISTRIBUTIONS = ("uniform", "logit_normal")
"""Training-time distributions of :func:`sample_times`."""


def matching_targets(
    x0: npt.ArrayLike,
    x1: npt.ArrayLike,
    t: npt.ArrayLike,
    method: str = "fm",
    sigma: float = 0.01,
    noise: npt.ArrayLike | None = None,
) -> tuple[Array, Array]:
    """The interpolant ``x_t`` and its velocity target ``u_t`` for each pair.

    * ``"fm"``: ``x_t = (1 - (1 - sigma) t) x_0 + t x_1``,
      ``u = x_1 - (1 - sigma) x_0`` (Lipman et al. 2022, eq. 20-23).
    * ``"rectified"``: the same with ``sigma = 0``, ``u = x_1 - x_0``.
    * ``"otcfm"``: the straight line plus ``sigma`` times ``noise`` (Tong et al. 2023);
      the pairing itself is :func:`ot_pairing`.
    * ``"trig"``: ``x_t = cos(pi t / 2) x_0 + sin(pi t / 2) x_1 + gamma(t) z`` with
      ``gamma = sigma t (1 - t)`` and ``z = noise`` (Albergo and Vanden-Eijnden 2022).

    Parameters
    ----------
    x0, x1 : array_like
        ``(n, d)`` noise and data.
    t : array_like
        ``(n,)`` times in ``[0, 1]``.
    method : str
        One of :data:`MATCHING_METHODS`.
    sigma : float
        ``sigma_min`` (``"fm"``), the path noise (``"otcfm"``) or the latent scale
        (``"trig"``).
    noise : array_like or None
        ``(n, d)`` standard normal draws for ``"otcfm"`` and ``"trig"``; zeros if None.

    Returns
    -------
    xt : numpy.ndarray
        ``(n, d)`` points on the paths at times ``t``.
    u : numpy.ndarray
        ``(n, d)`` velocities, the regression targets.

    Raises
    ------
    ValueError
        An unknown ``method``.

    Examples
    --------
    >>> xt, u = matching_targets([[0.0, 0.0]], [[2.0, 4.0]], [0.25], "rectified")
    >>> xt.tolist(), u.tolist()
    ([[0.5, 1.0]], [[2.0, 4.0]])
    """
    if method not in MATCHING_METHODS:
        raise ValueError(f"method must be one of {MATCHING_METHODS}, not {method!r}")
    a, b = np.asarray(x0, dtype=np.float64), np.asarray(x1, dtype=np.float64)
    tt = np.asarray(t, dtype=np.float64).reshape(-1, 1)
    z = np.zeros_like(a) if noise is None else np.asarray(noise, dtype=np.float64)
    if method == "trig":
        c, s = np.cos(np.pi * tt / 2), np.sin(np.pi * tt / 2)
        gamma, dgamma = sigma * tt * (1 - tt), sigma * (1 - 2 * tt)
        return c * a + s * b + gamma * z, np.pi / 2 * (c * b - s * a) + dgamma * z
    if method == "fm":
        return (1 - (1 - sigma) * tt) * a + tt * b, b - (1 - sigma) * a
    xt = (1 - tt) * a + tt * b
    return (xt + sigma * z if method == "otcfm" else xt), b - a


def ot_pairing(x0: npt.ArrayLike, x1: npt.ArrayLike) -> Array:
    """Reorder ``x1`` so ``sum ||x0_i - x1_i||^2`` is minimal: the minibatch OT coupling.

    Parameters
    ----------
    x0, x1 : array_like
        ``(n, d)`` noise and data, with the same number of rows.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` rows of ``x1``, reordered so that row ``i`` is the partner of ``x0[i]``.

    Examples
    --------
    >>> ot_pairing([[0.0], [10.0]], [[9.0], [1.0]]).tolist()
    [[1.0], [9.0]]
    """
    a, b = np.asarray(x0, dtype=np.float64), np.asarray(x1, dtype=np.float64)
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
    return b[linear_assignment(cost)]


def sample_times(
    n: int,
    distribution: str = "uniform",
    loc: float = 0.0,
    scale: float = 1.0,
    seed: int | np.random.Generator = 0,
) -> Array:
    """Training times: uniform, or logit-normal ``t = sigmoid(loc + scale * N(0, 1))``.

    Esser et al. (2024) found logit-normal times, which concentrate training on the
    middle of the path where the velocity is hardest to predict, best among the
    samplers they compared for rectified flows.

    Parameters
    ----------
    n : int
        Number of times.
    distribution : {"uniform", "logit_normal"}
        The sampling distribution.
    loc, scale : float
        Mean and standard deviation of the normal under the sigmoid; ignored for
        ``"uniform"``. A positive ``loc`` favours times near the data (``t = 1``).
    seed : int or Generator
        Random seed or generator.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` times between 0 (noise) and 1 (data).

    Raises
    ------
    ValueError
        An unknown ``distribution``.

    Examples
    --------
    >>> t = sample_times(10000, "logit_normal", seed=0)
    >>> round(float(np.median(t)), 2)
    0.5
    """
    if distribution not in TIME_DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {TIME_DISTRIBUTIONS}, not {distribution!r}")
    gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if distribution == "uniform":
        return gen.uniform(size=n)
    return 1.0 / (1.0 + np.exp(-(loc + scale * gen.normal(size=n))))


def fit_matching(
    field: TanhMLP,
    data: npt.ArrayLike,
    method: str = "fm",
    steps: int = 1000,
    batch: int = 256,
    lr: float = 5e-3,
    sigma: float | None = None,
    times: str = "uniform",
    pairs: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
    seed: int = 0,
    time_loc: float = 0.0,
) -> MatchingResult:
    """Regress a time-dependent field on interpolant velocities with Adam.

    Parameters
    ----------
    field : TanhMLP
        A field with ``time=True``, trained in place.
    data : array_like
        ``(n, d)`` samples of the target (ignored when ``pairs`` is given).
    method : str
        One of :data:`MATCHING_METHODS`.
    steps, batch : int
        Adam steps and minibatch size.
    lr : float
        Learning rate.
    sigma : float or None
        Passed to :func:`matching_targets`; defaults to 0.01 for ``"fm"``, 0 for
        ``"rectified"`` and ``"otcfm"`` and 0.5 for ``"trig"``.
    times : str
        One of :data:`TIME_DISTRIBUTIONS`.
    pairs : tuple of array_like or None
        Fixed ``(x0, x1)`` couplings, as produced by :func:`reflow_pairs`; minibatches
        then draw whole pairs instead of independent noise.
    seed : int
        Minibatch, noise and time seed.
    time_loc : float
        The ``loc`` of logit-normal times (:func:`sample_times`); ignored for uniform.

    Returns
    -------
    MatchingResult
        The regression loss at every step.

    Raises
    ------
    ValueError
        An unknown ``method`` or ``times``.

    Examples
    --------
    >>> from generativeaikit import datasets
    >>> v = TanhMLP([2, 16, 2], time=True, rng=0)
    >>> r = fit_matching(v, datasets.moons(256).x, steps=50, batch=64)
    >>> bool(r.losses[-10:].mean() < r.losses[:10].mean()), r.method
    (True, 'fm')
    """
    if method not in MATCHING_METHODS:
        raise ValueError(f"method must be one of {MATCHING_METHODS}, not {method!r}")
    if times not in TIME_DISTRIBUTIONS:
        raise ValueError(f"times must be one of {TIME_DISTRIBUTIONS}, not {times!r}")
    s = sigma if sigma is not None else {"fm": 0.01, "trig": 0.5}.get(method, 0.0)
    X = np.asarray(data, dtype=np.float64)
    P0, P1 = (None, None) if pairs is None else (np.asarray(p, dtype=np.float64) for p in pairs)
    gen = np.random.default_rng(seed)
    opt = nn.Adam(field.parameters(), lr=lr)
    losses = np.empty(steps)
    start = time.perf_counter()
    for i in range(steps):
        if P0 is not None and P1 is not None:
            idx = gen.integers(0, len(P0), size=min(batch, len(P0)))
            x0, x1 = P0[idx], P1[idx]
        else:
            x1 = X[gen.integers(0, len(X), size=min(batch, len(X)))]
            x0 = gen.normal(size=x1.shape)
            if method == "otcfm":
                x1 = ot_pairing(x0, x1)
        t = sample_times(len(x0), times, loc=time_loc, seed=gen)
        xt, u = matching_targets(x0, x1, t, method, s, gen.normal(size=x0.shape))
        diff = field(nn.Tensor(xt), t) - u
        loss = (diff * diff).sum(axis=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[i] = loss.item()
    return MatchingResult(losses=losses, seconds=time.perf_counter() - start, method=method)


def integrate(field: TanhMLP, x0: npt.ArrayLike, steps: int = 16, solver: str = "euler") -> Array:
    """Solve ``dx/dt = v(x, t)`` from ``t = 0`` to ``t = 1``, without recording gradients.

    Parameters
    ----------
    field : TanhMLP
        A field with ``time=True``.
    x0 : array_like
        ``(n, d)`` starting points, normally standard normal noise.
    steps : int
        Number of equal steps.
    solver : {"euler", "rk4"}
        One field evaluation per step, or four.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` endpoints at ``t = 1``.

    Raises
    ------
    ValueError
        A ``solver`` other than ``"euler"`` or ``"rk4"``.

    Examples
    --------
    >>> v = TanhMLP([2, 4, 2], time=True, scale=0.0, rng=0)
    >>> v.layers[-1].bias.data[...] = [1.0, -1.0]  # the constant field (1, -1)
    >>> integrate(v, [[0.0, 0.0]], steps=1).tolist()
    [[1.0, -1.0]]
    """
    if solver not in ("euler", "rk4"):
        raise ValueError(f"solver must be 'euler' or 'rk4', not {solver!r}")
    with nn.no_grad():
        x = nn.Tensor(np.asarray(x0, dtype=np.float64))
        if solver == "rk4":
            (x,) = rk4(lambda s, t: (field(s[0], t),), (x,), 0.0, 1.0, steps)
        else:
            for k in range(steps):
                x = x + field(x, k / steps) * (1.0 / steps)
    return np.asarray(x.data)


def reflow_pairs(field: TanhMLP, n: int, steps: int = 32, seed: int = 0) -> tuple[Array, Array]:
    """Rectified flow's reflow coupling: noise ``x_0`` and the field's RK4 endpoint ``x_1``.

    Training a new field on these deterministic pairs straightens the flow, because
    the pairs' straight lines no longer cross (Liu et al. 2022, theorem 3.6).

    Parameters
    ----------
    field : TanhMLP
        A trained field with ``time=True``.
    n : int
        Number of pairs.
    steps : int
        RK4 steps of the solver.
    seed : int
        Noise seed.

    Returns
    -------
    x0 : numpy.ndarray
        ``(n, d)`` noise.
    x1 : numpy.ndarray
        ``(n, d)`` endpoints; pass ``(x0, x1)`` as ``pairs`` to :func:`fit_matching`.

    Examples
    --------
    >>> v = TanhMLP([2, 4, 2], time=True, rng=0)
    >>> x0, x1 = reflow_pairs(v, 5)
    >>> x0.shape, x1.shape
    ((5, 2), (5, 2))
    """
    x0 = np.random.default_rng(seed).normal(size=(n, field.in_dim))
    return x0, integrate(field, x0, steps, "rk4")


def steps_report(
    field: TanhMLP,
    n: int = 512,
    steps: Sequence[int] = (1, 2, 4, 8, 16),
    fine: int = 64,
    seed: int = 0,
) -> StepsReport:
    """Straightness of a learned flow and the Euler error at each step count.

    Straightness ``S = int_0^1 E ||(x_1 - x_0) - v(x_t, t)||^2 dt`` (Liu et al. 2022)
    is measured along ``fine`` Euler steps, for which ``x_1 - x_0`` is exactly the
    mean velocity. The error at ``k`` steps is the mean distance between the
    ``k``-step Euler endpoint and a ``fine``-step RK4 endpoint from the same noise.

    Parameters
    ----------
    field : TanhMLP
        A trained field with ``time=True``.
    n : int
        Number of trajectories to average over.
    steps : sequence of int
        Euler step counts to test.
    fine : int
        Steps of the reference trajectories.
    seed : int
        Noise seed.

    Returns
    -------
    StepsReport
        The straightness, in squared data units, and the endpoint error at each step
        count, in data units.

    Examples
    --------
    >>> v = TanhMLP([2, 4, 2], time=True, scale=0.0, rng=0)
    >>> r = steps_report(v, n=8, steps=(1, 4))
    >>> r.straightness, r.error.tolist()  # a zero field is perfectly straight
    (0.0, [0.0, 0.0])
    """
    x0 = np.random.default_rng(seed).normal(size=(n, field.in_dim))
    with nn.no_grad():
        x, vs = nn.Tensor(x0), []
        for k in range(fine):
            v = field(x, k / fine)
            vs.append(v.data)
            x = x + v * (1.0 / fine)
    V = np.stack(vs)
    S = float((((x.data - x0)[None] - V) ** 2).sum(axis=-1).mean())
    ref = integrate(field, x0, fine, "rk4")
    err = [float(np.linalg.norm(integrate(field, x0, k) - ref, axis=1).mean()) for k in steps]
    return StepsReport(
        straightness=S, steps=np.asarray(steps, dtype=np.int64), error=np.asarray(err)
    )
