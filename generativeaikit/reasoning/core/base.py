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
    "ImplicitBayes",
    "MonitorHistory",
    "RefineHistory",
    "ReversalReport",
    "STaRHistory",
    "SearchCurve",
    "SelfConsistency",
    "SelfPlayHistory",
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
    transformer
        ``(K,)`` mean squared error divided by the input dimension, for the trained transformer.
    least_squares
        ``(K,)`` mean squared error divided by the input dimension, for least squares.
    gd_step
        ``(K,)`` mean squared error divided by the input dimension, for one gradient step.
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
    sample_accuracy
        Accuracy of one sample.
    greedy_accuracy
        Accuracy of greedy decoding.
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
        The chosen move: the most visited one after a tree search, the one with the
        highest mean reward after flat Monte Carlo.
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
    accuracy_clean
        Accuracy without the bias marker.
    accuracy_biased
        Accuracy with the bias marker.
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


@dataclass(frozen=True)
class ImplicitBayes:
    """Exact Bayesian in-context prediction against the number of examples.

    Attributes
    ----------
    shots
        ``(S,)`` numbers of in-context examples.
    accuracy
        ``(S,)`` share of prompts where the Bayes predictor names the same next token as
        a predictor told the true concept.
    posterior
        ``(S,)`` mean posterior probability of the true concept.
    """

    shots: IntArray
    accuracy: FloatArray
    posterior: FloatArray


@dataclass(frozen=True)
class RefineHistory:
    """Accuracy of a batch of answers over rounds of revision.

    Attributes
    ----------
    accuracy
        ``(R + 1,)`` accuracy of the drafts and after each round.
    fixed
        ``(R,)`` wrong answers made right in each round.
    broken
        ``(R,)`` right answers made wrong in each round.
    completions : tuple of str
        The answers after the last round.
    """

    accuracy: FloatArray
    fixed: IntArray
    broken: IntArray
    completions: tuple[str, ...]


@dataclass(frozen=True)
class SelfPlayHistory:
    """Policy and value tables after each iteration of self-play.

    Attributes
    ----------
    policy
        ``(I + 1, S + 1, M)`` probability of taking ``m + 1`` stones from each position;
        row 0 is the uniform start.
    value
        ``(I + 1, S + 1)`` expected result for the player to move, from -1 to 1.
    """

    policy: FloatArray
    value: FloatArray


@dataclass(frozen=True)
class ReversalReport:
    """How well a model recalls facts in and against the direction it read them.

    Attributes
    ----------
    forward
        Accuracy from name to description, as trained.
    backward_trained
        Accuracy from description to name for the facts also trained that way.
    backward
        The same for the facts trained only from name to description.
    in_context
        Accuracy on those facts when the prompt first states them forwards.
    logprob_right
        Mean log-probability of the right name in the ``backward`` questions.
    logprob_other
        Mean log-probability of the other names of that group.
    """

    forward: float
    backward_trained: float
    backward: float
    in_context: float
    logprob_right: float
    logprob_other: float


@dataclass(frozen=True)
class MonitorHistory:
    """A policy trained under a monitor, step by step.

    Attributes
    ----------
    steps
        ``(S,)`` gradient steps taken, from 0.
    hack_rate
        ``(S,)`` probability of a hack.
    recall
        ``(S,)`` share of hacks announced in the thought, which a reader of it catches.
    reward
        ``(S,)`` average reward before any penalty.
    """

    steps: IntArray
    hack_rate: FloatArray
    recall: FloatArray
    reward: FloatArray
