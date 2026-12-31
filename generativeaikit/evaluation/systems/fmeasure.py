"""Precision, recall and the F-measure.

C. W. Cleverdon, "The Cranfield tests on index language devices", *Aslib Proceedings*
19, 173 (1967).
C. J. van Rijsbergen, "Foundation of evaluation", *Journal of Documentation* 30, 365 (1974).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import PrecisionRecallCurve

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    BoolArray = npt.NDArray[np.bool_]
else:
    FloatArray = BoolArray = np.ndarray

__all__ = [
    "average_precision",
    "f_measure",
    "precision_recall",
    "precision_recall_curve",
]


def precision_recall(selected: BoolArray, relevant: BoolArray) -> tuple[float, float]:
    """Share of the selected items that are relevant, and of the relevant ones selected.

    .. math::

       P = \\frac{|S \\cap R|}{|S|}, \\qquad \\mathrm{Rec} = \\frac{|S \\cap R|}{|R|}.

    Neither counts the items that were rightly left out, so a large pile of irrelevant
    ones cannot flatter the system. Precision is 1 when nothing is selected.

    Parameters
    ----------
    selected : numpy.ndarray of bool
        ``(n,)``, True for the items the system returned.
    relevant : numpy.ndarray of bool
        ``(n,)``, True for the items it should have returned; at least one.

    Returns
    -------
    tuple of float
        Precision and recall.

    Examples
    --------
    >>> selected = np.array([True, True, False, False])
    >>> precision_recall(selected, np.array([True, False, False, False]))
    (0.5, 1.0)
    """
    v.array(selected, "selected", ndim=1, kind="b")
    v.array(relevant, "relevant", shape=(len(selected),), kind="b")
    if not relevant.any():
        raise ValueError("relevant must mark at least one item")
    hits, returned = int((selected & relevant).sum()), int(selected.sum())
    return hits / returned if returned else 1.0, hits / int(relevant.sum())


def f_measure(precision: float, recall: float, beta: float = 1.0) -> float:
    """Weighted harmonic mean of precision and recall.

    .. math::

       F_\\beta = \\frac{(1 + \\beta^2)\\, P\\, \\mathrm{Rec}}{\\beta^2 P + \\mathrm{Rec}}

    is one minus van Rijsbergen's effectiveness measure. Recall counts
    :math:`\\beta` times as much as precision. The harmonic mean stays close to the
    smaller of the two, so neither can be traded away.

    Parameters
    ----------
    precision : float
        Precision, from 0 to 1.
    recall : float
        Recall, from 0 to 1.
    beta : float, default 1.0
        Weight of recall relative to precision.

    Returns
    -------
    float
        The F-measure; 0 when precision and recall are both 0.

    Examples
    --------
    >>> f_measure(0.5, 1.0) == 2 / 3
    True
    """
    v.probability(precision, "precision")
    v.probability(recall, "recall")
    v.positive(beta, "beta")
    b2 = beta**2
    denom = b2 * precision + recall
    return (1 + b2) * precision * recall / denom if denom else 0.0


def precision_recall_curve(scores: FloatArray, relevant: BoolArray) -> PrecisionRecallCurve:
    """Precision and recall at every threshold on a score.

    Parameters
    ----------
    scores : numpy.ndarray
        ``(n,)`` scores; higher means more likely relevant.
    relevant : numpy.ndarray of bool
        ``(n,)``, True for the relevant items; at least one.

    Returns
    -------
    PrecisionRecallCurve
        One point per distinct score, from the strictest threshold to the loosest.

    Examples
    --------
    >>> relevant = np.array([True, False, True])
    >>> precision_recall_curve(np.array([0.9, 0.5, 0.1]), relevant).recall
    array([0.5, 0.5, 1. ])
    """
    v.array(scores, "scores", ndim=1, kind="f")
    v.array(relevant, "relevant", shape=(len(scores),), kind="b")
    if not relevant.any():
        raise ValueError("relevant must mark at least one item")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    last = np.append(ranked[1:] != ranked[:-1], True)
    hits, returned = np.cumsum(relevant[order])[last], (np.arange(len(scores)) + 1)[last]
    return PrecisionRecallCurve(ranked[last], hits / returned, hits / relevant.sum())


def average_precision(curve: PrecisionRecallCurve) -> float:
    """Area under the precision-recall curve, as a sum of steps.

    :math:`\\sum_k (\\mathrm{Rec}_k - \\mathrm{Rec}_{k-1})\\, P_k`. Without ties it is the
    mean precision at the rank of each relevant item. A random ranking scores about the
    fraction of relevant items.

    Parameters
    ----------
    curve : PrecisionRecallCurve
        The curve from :func:`precision_recall_curve`.

    Returns
    -------
    float
        The average precision, up to 1.

    Examples
    --------
    >>> relevant = np.array([True, False, True])
    >>> curve = precision_recall_curve(np.array([0.9, 0.5, 0.1]), relevant)
    >>> bool(np.isclose(average_precision(curve), (1 / 1 + 2 / 3) / 2))
    True
    """
    return float((np.diff(curve.recall, prepend=0.0) * curve.precision).sum())
