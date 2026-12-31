"""Cohen's kappa: agreement between two annotators beyond chance.

J. Cohen, "A coefficient of agreement for nominal scales", *Educational and
Psychological Measurement* 20, 37 (1960).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import KappaResult

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:
    FloatArray = IntArray = np.ndarray

__all__ = [
    "agreement_table",
    "cohen_kappa",
    "kappa_from_table",
    "simulate_annotators",
]


def agreement_table(first: IntArray, second: IntArray, classes: int) -> IntArray:
    """Count how often the annotators gave each pair of labels.

    Parameters
    ----------
    first : numpy.ndarray of int
        ``(n,)`` labels of the first annotator, from 0 to ``classes - 1``.
    second : numpy.ndarray of int
        ``(n,)`` labels of the second annotator for the same items.
    classes : int
        Number of labels.

    Returns
    -------
    numpy.ndarray of int
        ``(classes, classes)`` counts: rows for the first annotator, columns for the
        second, agreements on the diagonal.

    Examples
    --------
    >>> agreement_table(np.array([0, 0, 1]), np.array([0, 1, 1]), 2)
    array([[1, 1],
           [0, 1]])
    """
    v.integer(classes, "classes", 1)
    v.array(first, "first", ndim=1, kind="iu")
    v.array(second, "second", shape=(len(first),), kind="iu")
    for labels in (first, second):
        if np.any((labels < 0) | (labels >= classes)):
            raise ValueError("labels must lie between 0 and classes - 1")
    counts = np.bincount(first * classes + second, minlength=classes**2)
    return np.asarray(counts.reshape(classes, classes), dtype=np.int64)


def kappa_from_table(table: IntArray) -> KappaResult:
    """Cohen's kappa from a table of label pairs.

    .. math::

       \\kappa = \\frac{p_o - p_e}{1 - p_e}, \\qquad
       p_o = \\sum_c p_{cc}, \\quad p_e = \\sum_c p_{c\\cdot}\\, p_{\\cdot c}.

    :math:`p_o` is the observed agreement and :math:`p_e` the agreement of two
    annotators who label at random, each with their own label frequencies. Kappa is 1
    for perfect agreement, 0 for chance and negative below chance.

    Parameters
    ----------
    table : numpy.ndarray of int
        ``(classes, classes)`` counts from :func:`agreement_table`.

    Returns
    -------
    KappaResult
        Kappa with the two agreements behind it.

    Raises
    ------
    ValueError
        The table is empty, or both annotators gave every item the same single label,
        which leaves kappa undefined.

    Examples
    --------
    >>> result = kappa_from_table(np.array([[20, 5], [10, 15]]))
    >>> round(result.observed, 6), round(result.expected, 6), round(result.kappa, 6)
    (0.7, 0.5, 0.4)
    """
    v.array(table, "table", ndim=2, kind="iu")
    v.array(table, "table", shape=(len(table), len(table)))
    if table.sum() == 0:
        raise ValueError("table must hold at least one item")
    p = table / table.sum()
    observed, expected = float(np.trace(p)), float(p.sum(1) @ p.sum(0))
    if expected > 1 - 1e-12:
        raise ValueError("kappa is undefined when both annotators use one and the same label")
    return KappaResult((observed - expected) / (1 - expected), observed, expected)


def cohen_kappa(first: IntArray, second: IntArray, classes: int) -> KappaResult:
    """Cohen's kappa from two lists of labels; see :func:`kappa_from_table`.

    Parameters
    ----------
    first : numpy.ndarray of int
        ``(n,)`` labels of the first annotator, from 0 to ``classes - 1``.
    second : numpy.ndarray of int
        ``(n,)`` labels of the second annotator for the same items.
    classes : int
        Number of labels.

    Returns
    -------
    KappaResult
        Kappa with the observed and the expected agreement.

    Examples
    --------
    >>> cohen_kappa(np.array([0, 1, 0, 1]), np.array([0, 1, 0, 1]), 2).kappa
    1.0
    """
    return kappa_from_table(agreement_table(first, second, classes))


def simulate_annotators(
    n: int, prevalence: float, accuracy: tuple[float, float], seed: int
) -> tuple[IntArray, IntArray]:
    """Two annotators who label the same yes/no items with independent mistakes.

    Parameters
    ----------
    n : int
        Number of items.
    prevalence : float
        Fraction of items whose true label is 1.
    accuracy : tuple of float
        Probability that each annotator gives the true label.
    seed : int
        Seed of the random generator.

    Returns
    -------
    tuple of numpy.ndarray
        ``(n,)`` labels of the first and of the second annotator.
    """
    v.integer(n, "n", 1)
    v.probability(prevalence, "prevalence")
    for a in accuracy:
        v.probability(a, "accuracy")
    v.seed(seed)
    rng = np.random.default_rng(seed)
    truth = rng.random(n) < prevalence
    labels = [np.where(rng.random(n) < a, truth, ~truth).astype(np.int64) for a in accuracy]
    return labels[0], labels[1]
