"""LLM-as-a-judge with a simulated position bias.

The judge is a logistic model, not an LLM: it prefers the answer shown first with
probability :math:`\\sigma(\\Delta/s + b)`, where :math:`\\Delta` is the true quality
gap (first minus second) and :math:`b` is a bonus for the first position.

L. Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena",
*NeurIPS Datasets and Benchmarks* (2023).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import JudgeStudy, PositionBiasFit
from generativeaikit.evaluation.utils.numerics import sigmoid

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    BoolArray = npt.NDArray[np.bool_]
else:
    FloatArray = BoolArray = np.ndarray

__all__ = [
    "debiased_preference",
    "first_position_rate",
    "fit_position_bias",
    "judge_design",
    "judge_pairs",
    "position_bias_nll",
    "position_bias_gradient",
    "position_consistency",
]


def judge_pairs(
    quality: FloatArray, position_bias: float, seed: int, scale: float = 1.0
) -> JudgeStudy:
    """Ask the biased judge about every pair twice, once in each order.

    Parameters
    ----------
    quality : numpy.ndarray
        ``(n, 2)`` true qualities of answers A and B.
    position_bias : float
        Logit added in favour of the answer shown first; 0 for a fair judge.
    seed : int
        Seed of the random generator.
    scale : float, default 1.0
        Quality gap worth one logit; larger means a noisier judge.

    Returns
    -------
    JudgeStudy
        Whether A won in each order, with the inputs.
    """
    v.array(quality, "quality", ndim=2, kind="f")
    if quality.shape[1] != 2:
        raise ValueError("quality needs two columns, A and B")
    v.positive(scale, "scale")
    v.seed(seed)
    rng = np.random.default_rng(seed)
    gap = (quality[:, 0] - quality[:, 1]) / scale
    a_first = rng.random(len(gap)) < sigmoid(gap + position_bias)
    b_first = ~(rng.random(len(gap)) < sigmoid(-gap + position_bias))
    return JudgeStudy(quality.copy(), a_first, b_first, float(position_bias))


def position_consistency(study: JudgeStudy) -> float:
    """Fraction of pairs whose verdict survives swapping the order.

    Parameters
    ----------
    study : JudgeStudy
        Verdicts from :func:`judge_pairs`.

    Returns
    -------
    float
        The fraction, from 0 to 1.
    """
    return float((study.a_first == study.b_first).mean())


def first_position_rate(study: JudgeStudy) -> float:
    """How often the first-shown answer wins; 0.5 for a fair judge on symmetric data.

    Parameters
    ----------
    study : JudgeStudy
        Verdicts from :func:`judge_pairs`.

    Returns
    -------
    float
        The rate over both orders, from 0 to 1.
    """
    return float(np.concatenate([study.a_first, ~study.b_first]).mean())


def debiased_preference(study: JudgeStudy) -> FloatArray:
    """Average over both orders: 1 (A), 0 (B) or 0.5 (inconsistent, a tie).

    Parameters
    ----------
    study : JudgeStudy
        Verdicts from :func:`judge_pairs`.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` preferences.
    """
    out: FloatArray = (study.a_first.astype(np.float64) + study.b_first) / 2
    return out


def judge_design(study: JudgeStudy) -> tuple[FloatArray, BoolArray]:
    """Stack both orders as (first-minus-second quality gap, first won).

    Parameters
    ----------
    study : JudgeStudy
        Verdicts from :func:`judge_pairs`.

    Returns
    -------
    tuple of numpy.ndarray
        ``(2n,)`` gaps and ``(2n,)`` booleans, the A-first order before the B-first one.
    """
    gap = study.quality[:, 0] - study.quality[:, 1]
    return np.concatenate([gap, -gap]), np.concatenate([study.a_first, ~study.b_first])


def position_bias_nll(params: FloatArray, diffs: FloatArray, prefer_first: BoolArray) -> float:
    """Mean logistic NLL of :math:`\\sigma(w\\Delta + b)`, ``params = (w, b)``.

    Parameters
    ----------
    params : numpy.ndarray
        ``(2,)``: the slope ``w`` and the bias ``b``.
    diffs : numpy.ndarray
        ``(m,)`` quality gaps, first minus second.
    prefer_first : numpy.ndarray of bool
        ``(m,)``, True where the first answer won.

    Returns
    -------
    float
        The mean loss, in nats.
    """
    s = np.where(prefer_first, 1.0, -1.0) * (params[0] * diffs + params[1])
    return float(np.logaddexp(0.0, -s).mean())


def position_bias_gradient(
    params: FloatArray, diffs: FloatArray, prefer_first: BoolArray
) -> FloatArray:
    """Hand-written gradient of :func:`position_bias_nll`.

    Parameters
    ----------
    params : numpy.ndarray
        ``(2,)``: the slope ``w`` and the bias ``b``.
    diffs : numpy.ndarray
        ``(m,)`` quality gaps, first minus second.
    prefer_first : numpy.ndarray of bool
        ``(m,)``, True where the first answer won.

    Returns
    -------
    numpy.ndarray
        ``(2,)`` derivatives for ``w`` and ``b``.
    """
    r = sigmoid(params[0] * diffs + params[1]) - prefer_first
    return np.array([(r * diffs).mean(), r.mean()])


def fit_position_bias(
    diffs: FloatArray, prefer_first: BoolArray, iterations: int = 50
) -> PositionBiasFit:
    """Newton's method for the two-parameter logistic regression.

    Parameters
    ----------
    diffs : numpy.ndarray
        ``(m,)`` quality gaps, first minus second, as from :func:`judge_design`.
    prefer_first : numpy.ndarray of bool
        ``(m,)``, True where the first answer won.
    iterations : int, default 50
        Largest number of Newton steps.

    Returns
    -------
    PositionBiasFit
        The fitted slope and bias.
    """
    v.array(diffs, "diffs", ndim=1, kind="f")
    v.integer(iterations, "iterations", 1)
    X = np.stack([diffs, np.ones_like(diffs)], 1)
    params = np.zeros(2)
    for _ in range(iterations):
        p = sigmoid(X @ params)
        H = (X * (p * (1 - p))[:, None]).T @ X / len(diffs) + 1e-12 * np.eye(2)
        step = np.linalg.solve(H, position_bias_gradient(params, diffs, prefer_first))
        params = params - step
        if np.abs(step).max() < 1e-12:
            break
    return PositionBiasFit(
        float(params[1]), float(params[0]), position_bias_nll(params, diffs, prefer_first)
    )
