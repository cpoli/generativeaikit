"""Brier score, its decomposition and proper scoring rules.

G. W. Brier, "Verification of forecasts expressed in terms of probability", *Monthly
Weather Review* 78, 1 (1950).
A. H. Murphy, "A new vector partition of the probability score", *Journal of Applied
Meteorology* 12, 595 (1973).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import BrierDecomposition

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:
    FloatArray = IntArray = np.ndarray

__all__ = [
    "brier_decomposition",
    "brier_score",
    "expected_penalty",
]


def brier_score(probs: FloatArray, labels: IntArray) -> float:
    """Mean squared distance between the forecast and what happened.

    .. math::

       \\mathrm{BS} = \\frac{1}{N} \\sum_i \\sum_c (p_{ic} - [y_i = c])^2,

    Brier's original form, summed over the classes: 0 is perfect and 2 is the worst.
    For two classes it is twice the mean squared error of the probability of one.

    Parameters
    ----------
    probs : numpy.ndarray
        ``(n, classes)`` forecast probabilities; each row sums to 1.
    labels : numpy.ndarray of int
        ``(n,)`` index of the class that occurred.

    Returns
    -------
    float
        The score, from 0 to 2; lower is better.

    Examples
    --------
    >>> brier_score(np.array([[1.0, 0.0], [0.5, 0.5]]), np.array([0, 1]))
    0.25
    """
    v.array(probs, "probs", ndim=2, kind="f")
    v.array(labels, "labels", shape=(len(probs),), kind="iu")
    target = np.eye(probs.shape[1])[labels]
    return float(((probs - target) ** 2).sum(1).mean())


def brier_decomposition(forecasts: FloatArray, outcomes: IntArray) -> BrierDecomposition:
    """Murphy's split of the two-class Brier score into three parts.

    Group the forecasts by their distinct values :math:`f_k`, each used :math:`n_k`
    times with event frequency :math:`\\bar o_k`, and let :math:`\\bar o` be the overall
    frequency. Then

    .. math::

       \\frac1N \\sum_i (f_i - o_i)^2
       = \\underbrace{\\frac1N \\sum_k n_k (f_k - \\bar o_k)^2}_{\\text{reliability}}
       - \\underbrace{\\frac1N \\sum_k n_k (\\bar o_k - \\bar o)^2}_{\\text{resolution}}
       + \\underbrace{\\bar o (1 - \\bar o)}_{\\text{uncertainty}}.

    The identity is exact only because equal forecasts are grouped. Round continuous
    forecasts first, or almost every group holds one event.

    Parameters
    ----------
    forecasts : numpy.ndarray
        ``(n,)`` probabilities of the event.
    outcomes : numpy.ndarray of int
        ``(n,)`` ones where the event happened and zeros where it did not.

    Returns
    -------
    BrierDecomposition
        The score and its three parts, with the groups behind them.

    Examples
    --------
    >>> d = brier_decomposition(np.array([0.5, 0.5, 1.0]), np.array([0, 1, 1]))
    >>> bool(np.isclose(d.score, d.reliability - d.resolution + d.uncertainty))
    True
    """
    v.array(forecasts, "forecasts", ndim=1, kind="f")
    v.array(outcomes, "outcomes", shape=(len(forecasts),), kind="iu")
    values, group = np.unique(forecasts, return_inverse=True)
    counts = np.bincount(group)
    frequency = np.bincount(group, weights=outcomes) / counts
    base, share = float(outcomes.mean()), counts / len(forecasts)
    return BrierDecomposition(
        score=float(((forecasts - outcomes) ** 2).mean()),
        reliability=float((share * (values - frequency) ** 2).sum()),
        resolution=float((share * (frequency - base) ** 2).sum()),
        uncertainty=base * (1 - base),
        values=values,
        frequencies=frequency,
        counts=counts,
    )


def expected_penalty(
    report: FloatArray, belief: float, rule: Literal["brier", "log", "absolute"] = "brier"
) -> FloatArray:
    """Penalty that a forecaster expects for each report, given what they believe.

    With belief :math:`q` and report :math:`p` the expected penalty is
    :math:`q\\,S(p, 1) + (1 - q)\\,S(p, 0)`. A rule is *proper* when no report beats
    :math:`p = q`. The squared and logarithmic rules are proper. The absolute error
    :math:`|p - o|` is not: it is smallest at 0 or 1, so it rewards overconfidence.

    Parameters
    ----------
    report : numpy.ndarray
        ``(n,)`` reported probabilities; strictly between 0 and 1 for ``"log"``.
    belief : float
        The probability that the forecaster believes.
    rule : {"brier", "log", "absolute"}, default "brier"
        Squared error, negative log-likelihood in nats, or absolute error.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` expected penalties; lower is better.

    Examples
    --------
    >>> reports = np.linspace(0.1, 0.9, 9)
    >>> float(reports[expected_penalty(reports, 0.7).argmin()].round(1))
    0.7
    >>> float(reports[expected_penalty(reports, 0.7, "absolute").argmin()].round(1))
    0.9
    """
    v.array(report, "report", ndim=1, kind="f")
    v.probability(belief, "belief")
    if rule == "brier":
        yes, no = (1 - report) ** 2, report**2
    elif rule == "log":
        yes, no = -np.log(report), -np.log1p(-report)
    elif rule == "absolute":
        yes, no = 1 - report, report
    else:
        raise ValueError("rule must be 'brier', 'log' or 'absolute'")
    return np.asarray(belief * yes + (1 - belief) * no)
