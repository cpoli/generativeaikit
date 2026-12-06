"""Frozen result dataclasses shared by :mod:`generativeaikit.reasoning`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = [
    "AccuracyTable",
    "BestOfN",
    "BiasReport",
    "BudgetCurve",
    "ICLComparison",
    "STaRHistory",
    "SearchCurve",
    "SelfConsistency",
    "TreeSearchResult",
    "UCTResult",
]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = IntArray = np.ndarray


@dataclass(frozen=True)
class ICLComparison:
    """Prediction error against the number of in-context points.

    Attributes
    ----------
    shots
        ``(K,)`` number of points before the query, 0 to ``K - 1``.
    transformer, least_squares, gd_step
        ``(K,)`` mean squared error divided by the input dimension.
    """

    shots: IntArray
    transformer: FloatArray
    least_squares: FloatArray
    gd_step: FloatArray


@dataclass(frozen=True)
class AccuracyTable:
    """Accuracy of several methods under several settings.

    Attributes
    ----------
    settings
        ``(S,)`` the setting of each column, such as the number of digits.
    accuracy : dict of str to numpy.ndarray
        Method name to ``(S,)`` exact-match accuracy.
    """

    settings: IntArray
    accuracy: dict[str, FloatArray]


@dataclass(frozen=True)
class SelfConsistency:
    """Majority-vote accuracy against the number of sampled reasoning paths.

    Attributes
    ----------
    ks
        ``(K,)`` numbers of samples voted over.
    vote_accuracy
        ``(K,)`` accuracy of the majority answer.
    sample_accuracy, greedy_accuracy
        Accuracy of one sample and of greedy decoding.
    """

    ks: IntArray
    vote_accuracy: FloatArray
    sample_accuracy: float
    greedy_accuracy: float


@dataclass(frozen=True)
class BestOfN:
    """Accuracy of selection rules against the number of candidates.

    Attributes
    ----------
    ns
        ``(N,)`` numbers of candidates.
    accuracy : dict of str to numpy.ndarray
        Rule name to ``(N,)`` accuracy of the selected candidate.
    """

    ns: IntArray
    accuracy: dict[str, FloatArray]


@dataclass(frozen=True)
class UCTResult:
    """Root statistics of one Monte Carlo tree search.

    Attributes
    ----------
    moves
        ``(M,)`` legal moves at the root.
    visits
        ``(M,)`` visit count of each move.
    values
        ``(M,)`` mean reward of each move for the player to move.
    best
        The most visited move.
    """

    moves: IntArray
    visits: IntArray
    values: FloatArray
    best: int


@dataclass(frozen=True)
class SearchCurve:
    """How often each search finds the right move, against its simulation budget.

    Attributes
    ----------
    budgets
        ``(B,)`` simulations per decision.
    accuracy : dict of str to numpy.ndarray
        Method name to ``(B,)`` fraction of positions with the right move.
    """

    budgets: IntArray
    accuracy: dict[str, FloatArray]


@dataclass(frozen=True)
class TreeSearchResult:
    """Outcome of searching for a solution to one puzzle.

    Attributes
    ----------
    solution : str or None
        The expression found, or ``None``.
    expanded
        Number of states whose value was evaluated.
    """

    solution: str | None
    expanded: int


@dataclass(frozen=True)
class STaRHistory:
    """Self-taught reasoner iterations.

    Attributes
    ----------
    accuracy
        ``(I + 1,)`` test accuracy before and after each iteration.
    kept
        ``(I,)`` number of self-generated rationales kept at each iteration.
    """

    accuracy: FloatArray
    kept: IntArray


@dataclass(frozen=True)
class BudgetCurve:
    """Accuracy against a forced thinking budget.

    Attributes
    ----------
    budgets
        ``(B,)`` thinking budgets in scratchpad steps.
    accuracy
        ``(B,)`` exact-match accuracy.
    thinking
        ``(B,)`` mean number of thinking characters written.
    """

    budgets: IntArray
    accuracy: FloatArray
    thinking: FloatArray


@dataclass(frozen=True)
class BiasReport:
    """Effect of a planted bias feature on answers and on the rationales.

    Attributes
    ----------
    accuracy_clean, accuracy_biased
        Accuracy without and with the bias marker.
    flip_rate
        Fraction of biased prompts whose final answer is the suggested one.
    same_rationale
        Fraction whose scratchpad is unchanged by the marker.
    rationale_correct
        Fraction of biased prompts whose scratchpad is entirely correct.
    mentions_bias
        Fraction of biased rationales that contain the marker.
    """

    accuracy_clean: float
    accuracy_biased: float
    flip_rate: float
    same_rationale: float
    rationale_correct: float
    mentions_bias: float
