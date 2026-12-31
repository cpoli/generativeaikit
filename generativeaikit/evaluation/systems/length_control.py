"""Length-controlled win rates for LLM judges.

Y. Dubois, B. Galambosi, P. Liang and T. B. Hashimoto, "Length-controlled AlpacaEval: a
simple way to debias automatic evaluators", arXiv:2404.04475 (2024).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import LengthControlFit, LengthStudy
from generativeaikit.evaluation.systems.judge import fit_position_bias
from generativeaikit.evaluation.utils.numerics import sigmoid

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    BoolArray = npt.NDArray[np.bool_]
else:
    FloatArray = BoolArray = np.ndarray

__all__ = [
    "length_controlled_win_rate",
    "length_feature",
    "simulate_length_study",
]


def length_feature(lengths: FloatArray, baseline: FloatArray) -> FloatArray:
    """Squashed difference in length, :math:`\\tanh(\\Delta / \\operatorname{std}(\\Delta))`.

    Parameters
    ----------
    lengths : numpy.ndarray
        ``(n,)`` lengths of the model's answers.
    baseline : numpy.ndarray
        ``(n,)`` lengths of the baseline's answers to the same instructions.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` values between -1 and 1; 0 for answers of equal length.

    Examples
    --------
    >>> length_feature(np.array([10.0, 30.0]), np.array([20.0, 20.0])).round(3)
    array([-0.762,  0.762])
    """
    v.array(lengths, "lengths", ndim=1, kind="f")
    v.array(baseline, "baseline", shape=(len(lengths),), kind="f")
    gap = lengths - baseline
    spread = gap.std()
    return np.asarray(np.tanh(gap / spread)) if spread > 0 else np.sign(gap)


def length_controlled_win_rate(
    wins: BoolArray, lengths: FloatArray, baseline: FloatArray
) -> LengthControlFit:
    """What the win rate would be if both answers had the same length.

    Fit a logistic regression to the judge's verdicts,

    .. math::

       P(\\text{model beats baseline}) = \\sigma(\\theta + \\phi\\, x), \\qquad
       x = \\tanh\\!\\left(\\frac{\\Delta}{\\operatorname{std}(\\Delta)}\\right),

    with :math:`\\Delta` the difference in length, then predict at :math:`x = 0`. The
    paper's model has a third term for the difficulty of each instruction, which it
    learns from many models; this version leaves it out.

    Parameters
    ----------
    wins : numpy.ndarray of bool
        ``(n,)``, True where the judge preferred the model.
    lengths : numpy.ndarray
        ``(n,)`` lengths of the model's answers.
    baseline : numpy.ndarray
        ``(n,)`` lengths of the baseline's answers.

    Returns
    -------
    LengthControlFit
        The raw and the length-controlled win rate, with the two coefficients.
    """
    x = length_feature(lengths, baseline)
    v.array(wins, "wins", shape=(len(x),), kind="b")
    fit = fit_position_bias(x, wins)
    return LengthControlFit(
        float(wins.mean()), float(sigmoid(np.array(fit.bias))), fit.bias, fit.weight
    )


def simulate_length_study(
    n: int, quality: float, verbosity: float, length_bias: float, seed: int
) -> LengthStudy:
    """A judge that compares a model with a baseline and likes longer answers.

    Baseline lengths are log-normal around 200 words, and the model's are
    ``verbosity`` times independent draws from the same distribution. The judge prefers
    the model with probability
    :math:`\\sigma(q + b \\log(\\ell / \\ell_0))`, with :math:`q` the ``quality`` and :math:`b` the
    ``length_bias``,
    which is not the form that :func:`length_controlled_win_rate` fits.

    Parameters
    ----------
    n : int
        Number of instructions.
    quality : float
        True advantage of the model, in logits; 0 for equally good answers.
    verbosity : float
        Typical length of the model's answers relative to the baseline's.
    length_bias : float
        Logits the judge adds when an answer is :math:`e` times longer.
    seed : int
        Seed of the random generator.

    Returns
    -------
    LengthStudy
        The verdicts, both lengths and the win rate of an unbiased judge.
    """
    v.integer(n, "n", 2)
    v.positive(verbosity, "verbosity")
    v.seed(seed)
    rng = np.random.default_rng(seed)
    baseline = 200 * np.exp(0.5 * rng.standard_normal(n))
    lengths = verbosity * 200 * np.exp(0.5 * rng.standard_normal(n))
    logits = quality + length_bias * np.log(lengths / baseline)
    fair = float(sigmoid(np.array(quality)))
    return LengthStudy(rng.random(n) < sigmoid(logits), lengths, baseline, fair)
