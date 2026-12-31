"""Learning-rate schedules: plain functions of the step number (counted from 0)."""

from __future__ import annotations

import math

from generativeaikit import _validation

__all__ = ["constant", "cosine", "linear_warmup"]


def constant(step: int, lr: float) -> float:
    """The same rate at every step.

    Parameters
    ----------
    step : int
        Current step, counted from 0.
    lr : float
        Learning rate.

    Returns
    -------
    float
        `lr`, at every step.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.constant(10, 0.1)
    0.1
    """
    _validation.integer(step, "step")
    _validation.positive(lr, "lr")
    return float(lr)


def linear_warmup(step: int, lr: float, warmup: int) -> float:
    """``lr * min(1, (step + 1) / warmup)``: a linear ramp, then constant.

    Parameters
    ----------
    step : int
        Current step, counted from 0.
    lr : float
        Learning rate after the warmup.
    warmup : int
        Number of warmup steps, at least 1.

    Returns
    -------
    float
        Learning rate at `step`.

    References
    ----------
    P. Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour",
    arXiv:1706.02677, 2017, sec. 2.2.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> [nn.linear_warmup(s, 1.0, 4) for s in range(5)]
    [0.25, 0.5, 0.75, 1.0, 1.0]
    """
    _validation.integer(step, "step")
    _validation.positive(lr, "lr")
    _validation.integer(warmup, "warmup", minimum=1)
    return float(lr) * min(1.0, (step + 1) / warmup)


def cosine(step: int, lr: float, total: int, warmup: int = 0, min_lr: float = 0.0) -> float:
    """Linear warmup over ``warmup`` steps, then a half cosine from ``lr`` to ``min_lr``.

    After ``total`` steps the rate stays at ``min_lr``.

    Parameters
    ----------
    step : int
        Current step, counted from 0.
    lr : float
        Peak learning rate.
    total : int
        Step at which the rate reaches `min_lr`.
    warmup : int, default 0
        Number of linear warmup steps, fewer than `total`.
    min_lr : float, default 0.0
        Final learning rate, between 0 and `lr`.

    Returns
    -------
    float
        Learning rate at `step`.

    References
    ----------
    I. Loshchilov and F. Hutter, "SGDR: stochastic gradient descent with warm restarts",
    *ICLR*, 2017, eq. 5.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> [round(nn.cosine(s, 1.0, 4), 3) for s in range(5)]
    [1.0, 0.854, 0.5, 0.146, 0.0]
    """
    _validation.integer(step, "step")
    _validation.positive(lr, "lr")
    _validation.integer(total, "total", minimum=1)
    _validation.integer(warmup, "warmup")
    if warmup >= total:
        raise ValueError(f"warmup {warmup} must be shorter than total {total}")
    if isinstance(min_lr, bool) or not isinstance(min_lr, (int, float)):
        raise TypeError("min_lr must be a real number")
    if not 0 <= min_lr <= lr:
        raise ValueError(f"min_lr must lie in [0, lr], got {min_lr}")
    if step < warmup:
        return float(lr) * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (total - warmup))
    return float(min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * progress)))
