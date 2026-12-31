"""Score-based SDEs: reverse-time sampling, the probability flow ODE and exact likelihoods.

References
----------
Anderson, B. D. O. (1982). Reverse-time diffusion equation models. Stochastic Processes and
their Applications 12(3), 313-326.
Song, Y. et al. (2021). Score-based generative modeling through stochastic differential
equations. ICLR. arXiv:2011.13456.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit.diffusion.core.base import VESDE, VPSDE, FloatArray, GaussianMixture, Samples

__all__ = [
    "ScoreFn",
    "fd_divergence",
    "mixture_score",
    "ode_log_likelihood",
    "probability_flow_sample",
    "reverse_sde_sample",
]

ScoreFn = Callable[[FloatArray, float], FloatArray]
"""A time-dependent score ``s(x, t) ~ grad log p_t(x)``."""


def mixture_score(mixture: GaussianMixture, sde: VPSDE | VESDE) -> ScoreFn:
    """The exact score of the SDE's marginal ``p_t`` when the data is ``mixture``.

    Parameters
    ----------
    mixture : GaussianMixture
        Distribution of the clean data.
    sde : VPSDE or VESDE
        Forward process.

    Returns
    -------
    callable
        Score ``s(x, t)``: points ``(n, d)`` and a time in ``[0, 1]`` in, ``(n, d)`` out.
    """

    def score(x: FloatArray, t: float) -> FloatArray:
        return mixture.noised(*sde.marginal(t)).score(x)

    return score


def reverse_sde_sample(
    score_fn: ScoreFn,
    sde: VPSDE | VESDE,
    x_T: FloatArray,
    steps: int,
    rng: np.random.Generator,
    t_min: float = 1e-3,
    save_every: int = 0,
) -> Samples:
    """Euler-Maruyama on ``dx = [f - g^2 grad log p_t] dt + g dw_bar`` from 1 to ``t_min``.

    Anderson (1982): the reversal of a diffusion is a diffusion whose drift is corrected by
    the score; Song et al. (2021) learn that score.

    Parameters
    ----------
    score_fn : callable
        Score ``s(x, t)`` of the noised data, with ``t`` in ``[0, 1]``.
    sde : VPSDE or VESDE
        Forward process to reverse.
    x_T : ndarray
        Starting points at ``t = 1``, shape ``(n, d)``, normal with standard deviation
        ``sde.prior_std()``.
    steps : int
        Number of equal time steps.
    rng : numpy.random.Generator
        Source of the noise.
    t_min : float, default 1e-3
        Time at which to stop, above 0, where the score can diverge.
    save_every : int, default 0
        Steps between two saved states; 0 keeps only the start and the end.

    Returns
    -------
    Samples
        Samples, saved states and number of score evaluations, `steps`.

    Examples
    --------
    >>> m = GaussianMixture(np.array([[-2.0], [2.0]]), np.ones(2) / 2, 0.3)
    >>> sde = VPSDE()
    >>> rng = np.random.default_rng(0)
    >>> x_T = rng.standard_normal((4000, 1))
    >>> out = reverse_sde_sample(mixture_score(m, sde), sde, x_T, 500, rng)
    >>> round(float(np.abs(out.x).mean()), 1)
    2.0
    """
    ts = np.linspace(1.0, t_min, steps + 1)
    x = np.array(x_T, dtype=np.float64)
    path = [x]
    for i in range(steps):
        t, dt = float(ts[i]), float(ts[i] - ts[i + 1])
        g = sde.diffusion(t)
        x = x - (sde.drift(x, t) - g**2 * score_fn(x, t)) * dt
        x = x + g * np.sqrt(dt) * rng.standard_normal(x.shape)
        if save_every and (i + 1) % save_every == 0:
            path.append(x)
    if path[-1] is not x:
        path.append(x)
    return Samples(x, np.stack(path), steps)


def _flow(score_fn: ScoreFn, sde: VPSDE | VESDE, x: FloatArray, t: float) -> FloatArray:
    out: FloatArray = sde.drift(x, t) - 0.5 * sde.diffusion(t) ** 2 * score_fn(x, t)
    return out


def probability_flow_sample(
    score_fn: ScoreFn,
    sde: VPSDE | VESDE,
    x_T: FloatArray,
    steps: int,
    t_min: float = 1e-3,
    save_every: int = 0,
) -> Samples:
    """Heun's method on the probability flow ODE ``dx/dt = f - g^2/2 grad log p_t``, 1 to ``t_min``.

    The ODE has the same marginals as the SDE but is deterministic (Song et al. 2021, eq. 13).

    Parameters
    ----------
    score_fn : callable
        Score ``s(x, t)`` of the noised data, with ``t`` in ``[0, 1]``.
    sde : VPSDE or VESDE
        Forward process to reverse.
    x_T : ndarray
        Starting points at ``t = 1``, shape ``(n, d)``, normal with standard deviation
        ``sde.prior_std()``.
    steps : int
        Number of equal time steps.
    t_min : float, default 1e-3
        Time at which to stop, above 0, where the score can diverge.
    save_every : int, default 0
        Steps between two saved states; 0 keeps only the start and the end.

    Returns
    -------
    Samples
        Samples, saved states and number of score evaluations, ``2 * steps``.
    """
    ts = np.linspace(1.0, t_min, steps + 1)
    x = np.array(x_T, dtype=np.float64)
    path = [x]
    for i in range(steps):
        t, s = float(ts[i]), float(ts[i + 1])
        d1 = _flow(score_fn, sde, x, t)
        x_e = x + (s - t) * d1
        x = x + 0.5 * (s - t) * (d1 + _flow(score_fn, sde, x_e, s))
        if save_every and (i + 1) % save_every == 0:
            path.append(x)
    if path[-1] is not x:
        path.append(x)
    return Samples(x, np.stack(path), 2 * steps)


def fd_divergence(
    fn: Callable[[FloatArray], FloatArray], x: FloatArray, h: float = 1e-4
) -> FloatArray:
    """``tr d fn / dx`` per row of ``(n, d)`` points by central differences (``2 d`` calls).

    Parameters
    ----------
    fn : callable
        Vector field: points ``(n, d)`` in, vectors ``(n, d)`` out.
    x : ndarray
        Points, shape ``(n, d)``.
    h : float, default 1e-4
        Half-width of the difference, in the units of `x`.

    Returns
    -------
    ndarray
        Divergence at each point, shape ``(n,)``.

    Examples
    --------
    >>> round(float(fd_divergence(lambda x: 3 * x, np.ones((1, 2)))[0]), 6)
    6.0
    """
    out = np.zeros(len(x))
    for j in range(x.shape[1]):
        e = np.zeros(x.shape[1])
        e[j] = h
        out += (fn(x + e)[:, j] - fn(x - e)[:, j]) / (2 * h)
    return out


def ode_log_likelihood(
    score_fn: ScoreFn,
    sde: VPSDE | VESDE,
    x: FloatArray,
    steps: int = 100,
    t_min: float = 1e-3,
    divergence: Callable[[FloatArray, float], FloatArray] | None = None,
) -> FloatArray:
    """``log p_{t_min}(x)`` by the instantaneous change of variables along the flow ODE.

    ``log p_0(x_0) = log p_1(x_1) + int_0^1 div f~(x_t, t) dt`` with ``f~ = f - g^2 s / 2``,
    integrated with Heun's method (Song et al. 2021, appendix D.2; Chen et al. 2018).
    ``divergence(x, t)`` is ``tr grad s``; it defaults to finite differences of ``score_fn``.

    Parameters
    ----------
    score_fn : callable
        Score ``s(x, t)`` of the noised data, with ``t`` in ``[0, 1]``.
    sde : VPSDE or VESDE
        Forward process.
    x : ndarray
        Points to evaluate, shape ``(n, d)``.
    steps : int, default 100
        Number of equal time steps.
    t_min : float, default 1e-3
        Time at which `x` lives, above 0, where the score can diverge.
    divergence : callable, optional
        Divergence of the score as a function of ``(x, t)``, shape ``(n,)``. Default: finite
        differences, which cost ``2 d`` score calls each.

    Returns
    -------
    ndarray
        Log likelihoods in nats, shape ``(n,)``.

    Examples
    --------
    >>> m = GaussianMixture(np.array([[-1.0, 0.0], [1.0, 1.0]]), np.ones(2) / 2, 0.5)
    >>> sde, x = VPSDE(), m.sample(5, 0)[0]
    >>> ll = ode_log_likelihood(mixture_score(m, sde), sde, x, 200)
    >>> np.allclose(ll, m.noised(*sde.marginal(1e-3)).log_prob(x), rtol=1e-6, atol=0.01)
    True
    """
    d = x.shape[1]

    def div(z: FloatArray, t: float) -> FloatArray:
        tr = fd_divergence(lambda u: score_fn(u, t), z) if divergence is None else divergence(z, t)
        out: FloatArray = sde.drift_divergence(d, t) - 0.5 * sde.diffusion(t) ** 2 * tr
        return out

    ts = np.linspace(t_min, 1.0, steps + 1)
    z = np.array(x, dtype=np.float64)
    acc = np.zeros(len(x))
    for i in range(steps):
        t, s = float(ts[i]), float(ts[i + 1])
        h = s - t
        d1, k1 = _flow(score_fn, sde, z, t), div(z, t)
        z_e = z + h * d1
        d2, k2 = _flow(score_fn, sde, z_e, s), div(z_e, s)
        z = z + 0.5 * h * (d1 + d2)
        acc += 0.5 * h * (k1 + k2)
    std = sde.prior_std()
    prior = -0.5 * (z**2).sum(1) / std**2 - 0.5 * d * np.log(2 * np.pi * std**2)
    out: FloatArray = prior + acc
    return out
