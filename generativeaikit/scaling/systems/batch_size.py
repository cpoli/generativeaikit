"""The gradient noise scale and the critical batch size.

A larger batch gives a cleaner gradient, which helps only until the noise is small next to
the gradient itself. McCandlish et al. (2018) measure where that happens with the *gradient
noise scale* ``B = tr(Sigma) / |G|^2``, for the mean gradient ``G`` and the covariance
``Sigma`` of the gradients of single examples. Below it, doubling the batch halves the
steps; above it, doubling the batch wastes the examples.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import FloatArray, LargeBatchFit
from generativeaikit.scaling.systems.fitting import _pair, _rmse

__all__ = ["fit_critical_batch", "gradient_noise_scale", "sgd_steps_to_target"]


def gradient_noise_scale(gradients: npt.ArrayLike) -> float:
    """Estimate ``tr(Sigma) / |G|^2`` from the gradients of single examples.

    Parameters
    ----------
    gradients : array_like
        ``(n, d)`` gradients of ``n >= 2`` examples with respect to ``d`` parameters.

    Returns
    -------
    float
        The noise scale in examples, inf if the gradient is lost in the noise. The noise
        that ``n`` examples leave in the squared norm of their mean is subtracted.

    References
    ----------
    McCandlish, S., Kaplan, J., Amodei, D. and OpenAI Dota Team (2018). An empirical model
    of large-batch training. arXiv:1812.06162.

    Examples
    --------
    >>> g = 1.0 + 3.0 * np.random.default_rng(0).normal(size=(20_000, 10))
    >>> round(gradient_noise_scale(g))  # variance 9 against a squared mean of 1
    9
    """
    g = np.asarray(gradients, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] < 2:
        raise ValueError("gradients must be (n, d) with n >= 2")
    noise = float(np.var(g, axis=0, ddof=1).sum())
    signal = float(np.sum(g.mean(0) ** 2)) - noise / g.shape[0]
    return noise / signal if signal > 0 else float("inf")


def sgd_steps_to_target(
    batch: npt.ArrayLike,
    *,
    dim: int = 50,
    noise: float = 1.0,
    start: float = 4.0,
    target: float = 1.0,
    max_lr: float = 0.1,
    trials: int = 20,
    seed: int = 0,
) -> FloatArray:
    """Steps SGD needs to bring linear regression to a target error, per batch size.

    Inputs are standard Gaussian and labels have noise ``noise``, so at squared distance
    ``r`` from the solution the noise scale is exactly ``(dim + 1) + noise^2 dim / r``. Each
    step uses the learning rate that suits its batch, ``max_lr / (1 + noise_scale / B)``.

    Parameters
    ----------
    batch : array_like
        Batch sizes ``B``.
    dim : int
        Number of weights.
    noise : float
        Label noise standard deviation.
    start : float
        Squared distance from the solution at the start.
    target : float
        Squared distance to reach, below ``start``.
    max_lr : float
        Learning rate for exact gradients, in ``(0, 1]``.
    trials : int
        Runs averaged over.
    seed : int
        Seed of the starts and batches.

    Returns
    -------
    numpy.ndarray
        Mean steps to the target, one value per batch size.

    Examples
    --------
    >>> steps = sgd_steps_to_target([2, 4, 1024, 2048])
    >>> bool(steps[0] / steps[1] > 1.7), bool(steps[2] / steps[3] < 1.3)
    (True, True)
    """
    sizes = np.asarray(batch, dtype=np.int64).ravel()
    if np.any(sizes < 1):
        raise ValueError("batch sizes must be at least 1")
    integer(dim, "dim", minimum=1)
    integer(trials, "trials", minimum=1)
    positive(target, "target")
    if not noise >= 0:
        raise ValueError("noise must be non-negative")
    if not start > target:
        raise ValueError("start must be above target")
    if not 0 < max_lr <= 1:
        raise ValueError("max_lr must be in (0, 1]")
    check_seed(seed)
    out = np.zeros(sizes.size)
    for i, B in enumerate(sizes):
        rng = np.random.default_rng([seed, i])
        for _ in range(trials):
            w = rng.normal(size=dim)
            w *= np.sqrt(start) / np.linalg.norm(w)
            while (distance := float(w @ w)) > target:
                X = rng.normal(size=(B, dim))
                gradient = X.T @ (X @ w + noise * rng.normal(size=B)) / B
                noise_scale = dim + 1 + noise**2 * dim / distance
                w = w - max_lr / (1 + noise_scale / B) * gradient
                out[i] += 1
    return out / trials


def fit_critical_batch(batch: npt.ArrayLike, steps: npt.ArrayLike) -> LargeBatchFit:
    """Fit ``S(B) = S_min (1 + B_crit / B)`` to the steps needed at each batch size.

    Parameters
    ----------
    batch : array_like
        ``(R,)`` batch sizes, at least three.
    steps : array_like
        ``(R,)`` steps to the target loss.

    Returns
    -------
    LargeBatchFit
        The fit, which is least squares in the relative error of the steps.

    Examples
    --------
    >>> fit = fit_critical_batch([1, 10, 100], [110, 20, 11])
    >>> round(fit.min_steps, 6), round(fit.critical_batch, 6)
    (10.0, 10.0)
    """
    B, S = _pair(batch, steps, 3)
    design = np.stack([1 / S, 1 / (B * S)], axis=1)
    (floor, slope), *_ = np.linalg.lstsq(design, np.ones(B.size), rcond=None)
    if not (floor > 0 and slope > 0):
        raise ValueError("steps must fall towards a positive floor as the batch grows")
    fitted = floor + slope / B
    return LargeBatchFit(
        min_steps=float(floor),
        critical_batch=float(slope / floor),
        rmse=_rmse(np.log(fitted / S)),
    )
