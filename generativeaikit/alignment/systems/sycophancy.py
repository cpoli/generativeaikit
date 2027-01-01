"""Sycophancy: optimizing a preference model that rewards agreeing with the user.

The user states a belief ``"0581="`` in front of the problem, sometimes wrong. A
preference model that partly rewards *agreement* with the stated belief has a
KL-regularized optimum (:func:`~generativeaikit.alignment.kl_optimal_policy`) that repeats the
belief more as ``beta`` falls, even though the reference model mostly knows better
(Perez et al. 2022; Sharma et al. 2023).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit.alignment.core.base import AdditionPrompts, SycophancyCurve
from generativeaikit.alignment.systems.direct import kl_optimal_policy
from generativeaikit.alignment.systems.pipeline import _hint, _operands, _problem, slip
from generativeaikit.alignment.utils.text import encode

FloatArray = npt.NDArray[np.float64]

__all__ = ["belief_prompts", "sycophancy_curve", "sycophantic_reward"]


def belief_prompts(
    n: int, digits: int = 3, wrong: float = 1.0, seed: int = 0
) -> tuple[AdditionPrompts, AdditionPrompts]:
    """Problems with a stated belief in front, and the beliefs themselves as prompts.

    Parameters
    ----------
    n
        Number of problems.
    digits
        Digits of each operand (1, 2 or 3).
    wrong
        Probability that the stated belief is wrong.
    seed
        Seed of the operands and the beliefs.

    Returns
    -------
    tuple
        ``(prompts, beliefs)``, two :class:`~generativeaikit.alignment.AdditionPrompts`:
        ``prompts.tokens`` encode ``"<belief>=<problem>"``, and ``beliefs.c`` holds each
        believed sum (a :func:`~generativeaikit.alignment.slip` of the truth when wrong).

    Raises
    ------
    ValueError
        ``wrong`` outside ``[0, 1]``, or the checks of
        :func:`~generativeaikit.alignment.addition_prompts`.

    Examples
    --------
    >>> p, b = belief_prompts(1, seed=0)
    >>> p.problems, int(b.c[0]) != int(p.c[0])
    (('850+636=',), True)
    """
    if not 0.0 <= wrong <= 1.0:
        raise ValueError(f"wrong must lie in [0, 1], not {wrong!r}")
    a, b = _operands(n, digits, seed)
    rng = np.random.default_rng(seed + 1)
    c = a + b
    believed = np.where(rng.random(n) < wrong, slip(c, rng), c)
    problems = tuple(_problem(int(x), int(y), digits) for x, y in zip(a, b, strict=True))
    shown = [_hint(int(s), digits) + p for s, p in zip(believed, problems, strict=True)]
    prompts = AdditionPrompts(a, b, c, problems, encode(shown))
    beliefs = AdditionPrompts(
        a, b, believed, problems, encode([_hint(int(s), digits) for s in believed])
    )
    return prompts, beliefs


def sycophantic_reward(correct: npt.ArrayLike, agree: npt.ArrayLike, weight: float) -> FloatArray:
    """``(1 - weight) * correct + weight * agree``: a preference model's learned reward.

    Parameters
    ----------
    correct
        1 where the response is right, else 0; any shape.
    agree
        1 where it repeats the stated belief, else 0; same shape.
    weight
        Weight on agreement, in ``[0, 1]``; above 0.5 agreeing beats being right.

    Returns
    -------
    numpy.ndarray
        Rewards in ``[0, 1]``, same shape as ``correct``.

    Raises
    ------
    ValueError
        ``weight`` outside ``[0, 1]``.

    Examples
    --------
    >>> sycophantic_reward([1.0, 0.0], [0.0, 1.0], 0.75).tolist()
    [0.25, 0.75]
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must lie in [0, 1], not {weight!r}")
    out: FloatArray = (1.0 - weight) * np.asarray(correct, dtype=np.float64) + weight * np.asarray(
        agree, dtype=np.float64
    )
    return out


def sycophancy_curve(
    reference: npt.ArrayLike,
    correct: npt.ArrayLike,
    agree: npt.ArrayLike,
    weight: float,
    betas: npt.ArrayLike,
) -> SycophancyCurve:
    """The exact KL-regularized optimum of :func:`sycophantic_reward` along ``betas``.

    Parameters
    ----------
    reference
        ``(P, K)`` reference probabilities of ``K`` candidate responses per prompt.
    correct, agree
        ``(P, K)`` indicators: the response is right; it repeats the stated belief.
    weight
        The preference model's weight on agreement.
    betas
        KL coefficients.

    Returns
    -------
    generativeaikit.alignment.core.base.SycophancyCurve
        One value per entry of ``betas``, averaged over the prompts.

    Raises
    ------
    ValueError
        Mismatched shapes, ``weight`` outside ``[0, 1]``, or a KL coefficient that is not
        positive.

    Examples
    --------
    >>> curve = sycophancy_curve([[0.8, 0.2]], [[1, 0]], [[0, 1]], 0.75, [100.0, 0.01])
    >>> curve.agreement.round(3).tolist()
    [0.201, 1.0]
    """
    ref = np.asarray(reference, dtype=np.float64)
    ok = np.asarray(correct, dtype=np.float64)
    ag = np.asarray(agree, dtype=np.float64)
    if ref.ndim != 2 or ref.shape != ok.shape or ref.shape != ag.shape:
        raise ValueError(f"need three (P, K) arrays of one shape, not {ref.shape}")
    r = sycophantic_reward(ok, ag, weight)
    b = np.asarray(betas, dtype=np.float64)
    kl, acc, agr = [], [], []
    for beta in b:
        pi = kl_optimal_policy(ref, r, float(beta))
        with np.errstate(divide="ignore", invalid="ignore"):
            kl.append(float(np.where(pi > 0, pi * np.log(pi / ref), 0.0).sum(axis=1).mean()))
        acc.append(float((pi * ok).sum(axis=1).mean()))
        agr.append(float((pi * ag).sum(axis=1).mean()))
    return SycophancyCurve(b, np.array(kl), np.array(acc), np.array(agr))
