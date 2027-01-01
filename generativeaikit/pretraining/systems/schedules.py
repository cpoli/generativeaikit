"""Learning-rate schedules: warm restarts, large-batch warmup, slanted triangles and WSD.

Like :func:`generativeaikit.neural.cosine`, each is a pure function of the step, to pass to
:func:`generativeaikit.neural.train` as ``schedule=lambda s: sgdr(s, ...)``.
"""

from __future__ import annotations

import math

from generativeaikit import _validation

__all__ = ["goyal_warmup", "linear_scaling", "sgdr", "slanted_triangular", "wsd"]


def sgdr(step: int, lr: float, period: int, mult: int = 1, min_lr: float = 0.0) -> float:
    """Cosine annealing with warm restarts (SGDR).

    The first cycle lasts ``period`` steps, each later one ``mult`` times longer; in a
    cycle at step :math:`t_{cur}` of :math:`T_i`

    .. math::

       \\eta = \\eta_{min} + \\tfrac12(\\eta - \\eta_{min})(1 + \\cos(\\pi t_{cur} / T_i)).

    Parameters
    ----------
    step
        Training step, from 0.
    lr
        Learning rate at the start of each cycle.
    period
        Length of the first cycle, in steps.
    mult
        Factor by which each cycle is longer than the one before.
    min_lr
        Learning rate that each cycle decays towards.

    Returns
    -------
    float
        Learning rate at ``step``.

    References
    ----------
    I. Loshchilov and F. Hutter, "SGDR: stochastic gradient descent with warm
    restarts", *ICLR*, 2017, eq. 5.

    Examples
    --------
    >>> from generativeaikit.pretraining import sgdr
    >>> [round(sgdr(s, 1.0, 4), 3) for s in range(6)]
    [1.0, 0.854, 0.5, 0.146, 1.0, 0.854]
    """
    _validation.integer(step, "step")
    _validation.positive(lr, "lr")
    _validation.integer(period, "period", minimum=1)
    _validation.integer(mult, "mult", minimum=1)
    t, length = step, period
    while t >= length:
        t -= length
        length *= mult
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t / length))


def linear_scaling(lr: float, batch: int, base_batch: int = 256) -> float:
    """Goyal et al.'s linear scaling rule: multiply the LR by ``batch / base_batch``.

    Parameters
    ----------
    lr
        Learning rate tuned at ``base_batch``.
    batch
        Batch size to train with.
    base_batch
        Batch size that ``lr`` was tuned for.

    Returns
    -------
    float
        The scaled learning rate.

    References
    ----------
    P. Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour",
    arXiv:1706.02677, 2017, sec. 2.1.

    Examples
    --------
    >>> generativeaikit.pretraining.linear_scaling(0.1, 8192)
    3.2
    """
    _validation.positive(lr, "lr")
    _validation.integer(batch, "batch", minimum=1)
    _validation.integer(base_batch, "base_batch", minimum=1)
    return lr * batch / base_batch


def goyal_warmup(step: int, lr: float, warmup: int, start: float = 0.0) -> float:
    """Gradual warmup: rise linearly from ``start`` to ``lr`` over ``warmup`` steps.

    Goyal et al. start from the small-batch LR; ``start=0`` gives the common form.

    Parameters
    ----------
    step
        Training step, from 0.
    lr
        Learning rate after the warmup.
    warmup
        Number of warmup steps; 0 means no warmup.
    start
        Learning rate at step 0. With 0 the first step does not move the weights.

    Returns
    -------
    float
        Learning rate at ``step``.

    References
    ----------
    P. Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour",
    arXiv:1706.02677, 2017, sec. 2.2.

    Examples
    --------
    >>> [generativeaikit.pretraining.goyal_warmup(s, 1.0, 4, start=0.5) for s in (0, 2, 4, 9)]
    [0.5, 0.75, 1.0, 1.0]
    """
    _validation.integer(step, "step")
    _validation.positive(lr, "lr")
    _validation.integer(warmup, "warmup")
    if warmup == 0 or step >= warmup:
        return lr
    return start + (lr - start) * step / warmup


def slanted_triangular(
    step: int, lr: float, total: int, cut_frac: float = 0.1, ratio: float = 32.0
) -> float:
    """ULMFiT's slanted triangular schedule: a short linear rise, a long linear decay.

    .. math::

       p = \\begin{cases} t / c & t < c \\\\ 1 - \\frac{t - c}{c(1/f - 1)} & \\text{else}
       \\end{cases},\\qquad \\eta_t = \\eta \\frac{1 + p(r - 1)}{r},
       \\qquad c = \\lfloor T f \\rfloor .

    Parameters
    ----------
    step
        Training step ``t``, from 0.
    lr
        Peak learning rate.
    total
        Total number of steps ``T``.
    cut_frac
        Fraction ``f`` of the steps spent rising, strictly between 0 and 1. The rise lasts
        at least one step.
    ratio
        Ratio ``r`` of the peak to the lowest learning rate.

    Returns
    -------
    float
        Learning rate at ``step``.

    References
    ----------
    J. Howard and S. Ruder, "Universal language model fine-tuning for text
    classification", *ACL*, 2018, eq. 3.

    Examples
    --------
    >>> [round(generativeaikit.pretraining.slanted_triangular(s, 1.0, 10), 3) for s in (0, 1, 9)]
    [0.031, 1.0, 0.139]
    """
    _validation.integer(step, "step")
    _validation.positive(lr, "lr")
    _validation.integer(total, "total", minimum=1)
    _validation.probability(cut_frac, "cut_frac")
    _validation.positive(ratio, "ratio")
    if not 0 < cut_frac < 1:
        raise ValueError("cut_frac must be strictly between 0 and 1")
    cut = max(1, math.floor(total * cut_frac))
    p = step / cut if step < cut else 1 - (step - cut) / (cut * (1 / cut_frac - 1))
    return lr * (1 + max(p, 0.0) * (ratio - 1)) / ratio


def wsd(
    step: int,
    lr: float,
    total: int,
    warmup: int = 0,
    decay: float = 0.1,
    min_lr: float = 0.0,
) -> float:
    """Warmup-stable-decay: linear warmup, a constant plateau, then a linear cooldown
    over the last ``decay`` fraction of ``total`` steps.

    The plateau needs no end date, so a run can be continued, and any checkpoint on it
    can be cooled down to give a finished model.

    Parameters
    ----------
    step
        Training step, from 0.
    lr
        Learning rate on the plateau.
    total
        Total number of steps.
    warmup
        Number of warmup steps; step 0 already trains at ``lr / warmup``.
    decay
        Fraction of ``total`` spent cooling down.
    min_lr
        Learning rate reached at ``step = total``, one step after the last.

    Returns
    -------
    float
        Learning rate at ``step``.

    References
    ----------
    S. Hu et al., "MiniCPM: unveiling the potential of small language models with
    scalable training strategies", *COLM*, 2024, sec. 4.

    Examples
    --------
    >>> [generativeaikit.pretraining.wsd(s, 1.0, 10, warmup=2, decay=0.2) for s in (0, 1, 5, 8, 9)]
    [0.5, 1.0, 1.0, 1.0, 0.5]
    """
    _validation.integer(step, "step")
    _validation.positive(lr, "lr")
    _validation.integer(total, "total", minimum=1)
    _validation.integer(warmup, "warmup")
    _validation.probability(decay, "decay")
    if step < warmup:
        return lr * (step + 1) / warmup
    start = total - round(decay * total)
    if step < start:
        return lr
    return lr - (lr - min_lr) * min(1.0, (step - start) / max(1, total - start))
