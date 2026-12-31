"""Fast solvers of the diffusion ODE: DPM-Solver and the multistep DPM-Solver++.

In the half log-SNR ``lambda = log(alpha / sigma)`` the linear part of the probability flow ODE
is solved exactly, and only an exponentially weighted integral of the network is approximated.

References
----------
Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C. & Zhu, J. (2022). DPM-Solver: a fast ODE solver for
diffusion probabilistic model sampling in around 10 steps. NeurIPS. arXiv:2206.00927.
Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C. & Zhu, J. (2022). DPM-Solver++: fast solver for guided
sampling of diffusion probabilistic models. arXiv:2211.01095.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.diffusion.core.base import VPSDE, FloatArray, Samples
from generativeaikit.diffusion.systems.sde import ScoreFn

__all__ = ["dpm_solver_pp_sample", "dpm_solver_sample", "half_log_snr", "time_from_half_log_snr"]


def half_log_snr(sde: VPSDE, t: float) -> float:
    """``lambda(t) = log(alpha_t / sigma_t)``, decreasing in ``t``.

    Parameters
    ----------
    sde : VPSDE
        Variance-preserving forward process.
    t : float
        Time in ``(0, 1]``.

    Returns
    -------
    float
        Half the logarithm of the signal-to-noise ratio.
    """
    alpha, sigma = sde.marginal(t)
    return float(np.log(alpha / sigma))


def time_from_half_log_snr(sde: VPSDE, lam: float) -> float:
    """The time at which the half log-SNR equals ``lam`` (Lu et al. 2022, appendix D.4).

    Parameters
    ----------
    sde : VPSDE
        Variance-preserving forward process with ``beta_max > beta_min``.
    lam : float
        Half log-SNR.

    Returns
    -------
    float
        Time ``t`` with ``half_log_snr(sde, t) == lam``.

    Examples
    --------
    >>> from generativeaikit.diffusion import VPSDE
    >>> t = time_from_half_log_snr(VPSDE(), half_log_snr(VPSDE(), 0.3))
    >>> bool(np.isclose(t, 0.3, rtol=1e-6))
    True
    """
    b0, db = sde.beta_min, sde.beta_max - sde.beta_min
    c = 2 * float(np.logaddexp(-2 * lam, 0.0))  # int_0^t beta = b0 t + db t^2 / 2 = c / 2
    return float(c / (b0 + np.sqrt(b0**2 + db * c)))


def _grid(sde: VPSDE, steps: int, t_min: float) -> FloatArray:
    out: FloatArray = np.linspace(half_log_snr(sde, 1.0), half_log_snr(sde, t_min), steps + 1)
    return out


def dpm_solver_sample(
    score_fn: ScoreFn,
    sde: VPSDE,
    x_T: FloatArray,
    steps: int,
    order: int = 2,
    t_min: float = 1e-3,
) -> Samples:
    """DPM-Solver-1, 2 or 3 (Lu et al. 2022), uniform in the log-SNR.

    Order 1 is DDIM. Orders 2 and 3 evaluate the network at intermediate noise levels to
    estimate its derivatives in ``lambda``.

    Parameters
    ----------
    score_fn : callable
        Score ``s(x, t)`` of the noised data; the noise prediction is ``-sigma_t s``.
    sde : VPSDE
        Forward process to reverse.
    x_T : ndarray
        Starting points at ``t = 1``, standard normal, shape ``(n, d)``.
    steps : int
        Number of steps; each costs `order` evaluations.
    order : {1, 2, 3}, default 2
        Order of accuracy.
    t_min : float, default 1e-3
        Time at which to stop, above 0, where the log-SNR diverges.

    Returns
    -------
    Samples
        Samples at `t_min`, the state after every step and the number of score evaluations,
        ``order * steps``.

    Raises
    ------
    ValueError
        If `order` is not 1, 2 or 3.
    """
    if order not in (1, 2, 3):
        raise ValueError(f"order must be 1, 2 or 3, not {order}")
    lams = _grid(sde, steps, t_min)
    x = np.array(x_T, dtype=np.float64)
    path = [x]

    def eps(z: FloatArray, lam: float) -> FloatArray:
        t = time_from_half_log_snr(sde, lam)
        out: FloatArray = -sde.marginal(t)[1] * score_fn(z, t)
        return out

    def scales(lam: float) -> tuple[float, float]:
        return sde.marginal(time_from_half_log_snr(sde, lam))

    for lam, lam_next in zip(lams[:-1].tolist(), lams[1:].tolist(), strict=True):
        h = lam_next - lam
        a0, a1, s1 = scales(lam)[0], *scales(lam_next)
        e0 = eps(x, lam)
        x_new = a1 / a0 * x - s1 * np.expm1(h) * e0
        if order == 2:
            am, sm = scales(lam + h / 2)
            u = am / a0 * x - sm * np.expm1(h / 2) * e0
            x_new = a1 / a0 * x - s1 * np.expm1(h) * eps(u, lam + h / 2)
        elif order == 3:
            r1, r2 = 1 / 3, 2 / 3
            aa, sa = scales(lam + r1 * h)
            ab, sb = scales(lam + r2 * h)
            d1 = eps(aa / a0 * x - sa * np.expm1(r1 * h) * e0, lam + r1 * h) - e0
            u = ab / a0 * x - sb * np.expm1(r2 * h) * e0
            u = u - sb * r2 / r1 * (np.expm1(r2 * h) / (r2 * h) - 1) * d1
            d2 = eps(u, lam + r2 * h) - e0
            x_new = x_new - s1 / r2 * (np.expm1(h) / h - 1) * d2
        x = x_new
        path.append(x)
    return Samples(x, np.stack(path), order * steps)


def dpm_solver_pp_sample(
    score_fn: ScoreFn, sde: VPSDE, x_T: FloatArray, steps: int, t_min: float = 1e-3
) -> Samples:
    """DPM-Solver++(2M): second order with one evaluation per step (Lu et al. 2022b).

    It works on the predicted clean data and extrapolates from the previous step's prediction
    instead of evaluating the network at an intermediate level.

    Parameters
    ----------
    score_fn : callable
        Score ``s(x, t)`` of the noised data.
    sde : VPSDE
        Forward process to reverse.
    x_T : ndarray
        Starting points at ``t = 1``, standard normal, shape ``(n, d)``.
    steps : int
        Number of steps, uniform in the log-SNR.
    t_min : float, default 1e-3
        Time at which to stop, above 0.

    Returns
    -------
    Samples
        Samples at `t_min`, the state after every step and the number of score evaluations,
        `steps`.
    """
    lams = _grid(sde, steps, t_min)
    h = float(lams[1] - lams[0])
    x = np.array(x_T, dtype=np.float64)
    path = [x]
    old: FloatArray | None = None
    for lam, lam_next in zip(lams[:-1].tolist(), lams[1:].tolist(), strict=True):
        t = time_from_half_log_snr(sde, lam)
        a0, s0 = sde.marginal(t)
        a1, s1 = sde.marginal(time_from_half_log_snr(sde, lam_next))
        x0 = (x + s0**2 * score_fn(x, t)) / a0
        d = x0 if old is None else 1.5 * x0 - 0.5 * old
        x = s1 / s0 * x - a1 * np.expm1(-h) * d
        old = x0
        path.append(x)
    return Samples(x, np.stack(path), steps)
