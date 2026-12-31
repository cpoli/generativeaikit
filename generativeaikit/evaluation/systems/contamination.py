"""Detecting benchmark contamination with Min-K% Prob.

A passage the model was trained on has few very surprising tokens. Min-K% Prob
averages the log-probabilities of the ``k`` fraction of least likely tokens; a
high value suggests the passage was seen.

W. Shi et al., "Detecting pretraining data from large language models",
arXiv:2310.16789 (2023); *ICLR* (2024).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import CharNGramModel
from generativeaikit.evaluation.systems.perplexity import char_log_probs

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray

__all__ = ["auroc", "membership_scores", "min_k_prob"]


def min_k_prob(log_probs: FloatArray, k: float = 0.2) -> float:
    """Mean of the lowest :math:`\\lceil kN \\rceil` token log-probabilities.

    Parameters
    ----------
    log_probs : numpy.ndarray
        ``(n,)`` natural-log probabilities, one per token.
    k : float, default 0.2
        Fraction of the tokens to keep, above 0 and at most 1.

    Returns
    -------
    float
        The mean, at most 0; higher suggests a text seen in training.

    Examples
    --------
    >>> min_k_prob(np.log(np.array([0.9, 0.5, 0.1, 0.8, 0.7])), k=0.4)  # doctest: +ELLIPSIS
    -1.497...
    """
    v.array(log_probs, "log_probs", ndim=1, kind="f")
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    if not len(log_probs):
        raise ValueError("log_probs is empty")
    m = math.ceil(k * len(log_probs))
    return float(np.sort(log_probs)[:m].mean())


def auroc(positive: FloatArray, negative: FloatArray) -> float:
    """Area under the ROC curve: :math:`P(s^+ > s^-) + \\tfrac12 P(s^+ = s^-)`.

    Computed from midranks (the Mann-Whitney statistic).

    Parameters
    ----------
    positive : numpy.ndarray
        ``(n,)`` scores of the positive class.
    negative : numpy.ndarray
        ``(m,)`` scores of the negative class.

    Returns
    -------
    float
        The area: 1 for perfect separation, 0.5 for chance.

    Examples
    --------
    >>> auroc(np.array([3.0, 2.0]), np.array([1.0, 2.0]))
    0.875
    """
    pos, neg = np.asarray(positive, dtype=np.float64), np.asarray(negative, dtype=np.float64)
    if not len(pos) or not len(neg):
        raise ValueError("both groups need at least one score")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    _, first, counts = np.unique(sorted_v, return_index=True, return_counts=True)
    mid = first + (counts + 1) / 2
    ranks[order] = np.repeat(mid, counts)
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def membership_scores(
    model: CharNGramModel,
    passages: Sequence[str],
    method: Literal["min_k", "loss"] = "min_k",
    k: float = 0.2,
) -> FloatArray:
    """Higher means 'more likely seen': Min-K% Prob, or the negative mean loss.

    Parameters
    ----------
    model : CharNGramModel
        Fitted character model from :func:`fit_char_ngram`.
    passages : sequence of str
        Texts to score.
    method : {"min_k", "loss"}, default "min_k"
        Which score to use.
    k : float, default 0.2
        Fraction of characters that Min-K% keeps; ``"loss"`` ignores it.

    Returns
    -------
    numpy.ndarray
        ``(len(passages),)`` scores.
    """
    if method not in ("min_k", "loss"):
        raise ValueError("method must be 'min_k' or 'loss'")
    out = []
    for p in passages:
        lp = char_log_probs(model, p)
        out.append(min_k_prob(lp, k) if method == "min_k" else float(lp.mean()))
    return np.array(out)
