"""Item response theory for benchmarks, and tinyBenchmarks-style subsampling.

The two-parameter logistic model gives model :math:`j` probability
:math:`\\sigma(a_i(\\theta_j - b_i))` of answering item :math:`i`. Fitted on many
models, it lets a few anchor items predict a new model's full-benchmark score.

F. M. Lord, *Applications of Item Response Theory to Practical Testing Problems*
(Erlbaum, 1980).
F. M. Polo et al., "tinyBenchmarks: evaluating LLMs with fewer examples",
*ICML* (2024).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import IRTData, IRTFit, TinyBenchmarkEstimate
from generativeaikit.evaluation.utils.clustering import kmeans
from generativeaikit.evaluation.utils.numerics import sigmoid

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
    BoolArray = npt.NDArray[np.bool_]
else:
    FloatArray = IntArray = BoolArray = np.ndarray

__all__ = [
    "estimate_ability",
    "fit_irt",
    "irt_loss_and_gradients",
    "irt_probabilities",
    "select_anchor_items",
    "simulate_responses",
    "tiny_benchmark_estimate",
]


def irt_probabilities(
    ability: FloatArray, discrimination: FloatArray, difficulty: FloatArray
) -> FloatArray:
    """:math:`\\sigma(a_i(\\theta_j - b_i))`, shape ``(models, items)``.

    Parameters
    ----------
    ability : numpy.ndarray
        ``(models,)`` abilities.
    discrimination : numpy.ndarray
        ``(items,)`` discriminations ``a``.
    difficulty : numpy.ndarray
        ``(items,)`` difficulties ``b``.

    Returns
    -------
    numpy.ndarray
        Probability that each model answers each item correctly.
    """
    return sigmoid(discrimination[None, :] * (ability[:, None] - difficulty[None, :]))


def simulate_responses(n_models: int, n_items: int, seed: int) -> IRTData:
    """Draw abilities, item parameters and Bernoulli responses from the 2PL model.

    Parameters
    ----------
    n_models : int
        Number of models.
    n_items : int
        Number of items.
    seed : int
        Seed of the random generator.

    Returns
    -------
    IRTData
        Responses ``(models, items)`` and the parameters behind them.
    """
    v.integer(n_models, "n_models", 1)
    v.integer(n_items, "n_items", 1)
    v.seed(seed)
    rng = np.random.default_rng(seed)
    theta = rng.standard_normal(n_models)
    a = np.exp(0.3 * rng.standard_normal(n_items))
    b = rng.standard_normal(n_items)
    y = rng.random((n_models, n_items)) < irt_probabilities(theta, a, b)
    return IRTData(y, theta, a, b)


def irt_loss_and_gradients(
    theta: FloatArray, alpha: FloatArray, b: FloatArray, responses: BoolArray, prior: float = 1.0
) -> tuple[float, FloatArray, FloatArray, FloatArray]:
    """Penalised mean NLL and its hand-written gradients, with :math:`a = e^{\\alpha}`.

    The penalty :math:`\\frac{\\lambda}{2N}(\\|\\theta\\|^2 + \\|\\alpha\\|^2 + \\|b\\|^2)`
    is the Gaussian prior of a MAP fit, :math:`N` the number of responses.

    Parameters
    ----------
    theta : numpy.ndarray
        ``(models,)`` abilities.
    alpha : numpy.ndarray
        ``(items,)`` log-discriminations.
    b : numpy.ndarray
        ``(items,)`` difficulties.
    responses : numpy.ndarray of bool
        ``(models, items)``, True where the answer is correct.
    prior : float, default 1.0
        Strength of the Gaussian prior; 0 turns it off.

    Returns
    -------
    tuple
        The loss, then its gradients for ``theta``, ``alpha`` and ``b``.
    """
    a = np.exp(alpha)
    diff = theta[:, None] - b[None, :]
    logit = a[None, :] * diff
    y = responses.astype(np.float64)
    n = y.size
    loss = float((np.logaddexp(0.0, logit) - y * logit).sum() / n)
    loss += prior / (2 * n) * float(theta @ theta + alpha @ alpha + b @ b)
    r = (sigmoid(logit) - y) / n
    g_theta = (r * a[None, :]).sum(1) + prior / n * theta
    g_alpha = (r * diff).sum(0) * a + prior / n * alpha
    g_b = -(r * a[None, :]).sum(0) + prior / n * b
    return loss, g_theta, g_alpha, g_b


def fit_irt(
    responses: BoolArray, iterations: int = 400, lr: float = 0.05, prior: float = 1.0
) -> IRTFit:
    """MAP fit by Adam on :math:`(\\theta, \\log a, b)`.

    Parameters
    ----------
    responses : numpy.ndarray of bool
        ``(models, items)``, True where the answer is correct.
    iterations : int, default 400
        Number of Adam steps.
    lr : float, default 0.05
        Learning rate.
    prior : float, default 1.0
        Strength of the Gaussian prior; 0 turns it off.

    Returns
    -------
    IRTFit
        Fitted abilities, discriminations and difficulties, and the loss at each step.
    """
    v.array(responses, "responses", ndim=2)
    v.integer(iterations, "iterations", 1)
    m_models, n_items = responses.shape
    params = [np.zeros(m_models), np.zeros(n_items), np.zeros(n_items)]
    m = [np.zeros_like(p) for p in params]
    s = [np.zeros_like(p) for p in params]
    losses = []
    for t in range(1, iterations + 1):
        loss, *grads = irt_loss_and_gradients(params[0], params[1], params[2], responses, prior)
        losses.append(loss)
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            s[i] = 0.999 * s[i] + 0.001 * g * g
            params[i] = params[i] - lr * (m[i] / (1 - 0.9**t)) / (
                np.sqrt(s[i] / (1 - 0.999**t)) + 1e-12
            )
    losses.append(irt_loss_and_gradients(params[0], params[1], params[2], responses, prior)[0])
    return IRTFit(params[0], np.exp(params[1]), params[2], np.array(losses))


def estimate_ability(
    correct: BoolArray, discrimination: FloatArray, difficulty: FloatArray, iterations: int = 30
) -> float:
    """MAP ability with a standard-normal prior, by Newton's method in one dimension.

    Parameters
    ----------
    correct : numpy.ndarray of bool
        ``(items,)``, True where the model answered correctly.
    discrimination : numpy.ndarray
        ``(items,)`` discriminations ``a``.
    difficulty : numpy.ndarray
        ``(items,)`` difficulties ``b``.
    iterations : int, default 30
        Number of Newton steps.

    Returns
    -------
    float
        The estimated ability.
    """
    y = correct.astype(np.float64)
    theta = 0.0
    for _ in range(iterations):
        p = sigmoid(discrimination * (theta - difficulty))
        grad = float((discrimination * (p - y)).sum()) + theta
        hess = float((discrimination**2 * p * (1 - p)).sum()) + 1.0
        theta -= grad / hess
    return theta


def select_anchor_items(responses: BoolArray, n: int, seed: int) -> tuple[IntArray, FloatArray]:
    """Cluster items by their correctness pattern across models; take each medoid.

    The weights are the cluster fractions and sum to 1. Models that agree on many items
    can leave a cluster empty, which gives fewer than ``n`` anchors.

    Parameters
    ----------
    responses : numpy.ndarray of bool
        ``(models, items)``, True where the answer is correct.
    n : int
        Number of clusters, so the largest number of anchors.
    seed : int
        Seed of the random generator.

    Returns
    -------
    tuple of numpy.ndarray
        Item index of each anchor, and the fraction of items it stands for.
    """
    v.integer(n, "n", 1)
    cols = responses.T.astype(np.float64)
    centers, labels = kmeans(cols, n, seed)
    anchors, weights = [], []
    for c in range(n):
        members = np.flatnonzero(labels == c)
        if not len(members):
            continue
        d = ((cols[members] - centers[c]) ** 2).sum(1)
        anchors.append(int(members[d.argmin()]))
        weights.append(len(members) / len(cols))
    return np.array(anchors, dtype=np.int64), np.array(weights)


def tiny_benchmark_estimate(
    correct_on_anchors: BoolArray,
    anchors: IntArray,
    weights: FloatArray,
    discrimination: FloatArray,
    difficulty: FloatArray,
) -> TinyBenchmarkEstimate:
    """Predict full-benchmark accuracy from a model's results on the anchor items.

    The anchor estimate is :math:`\\sum_k w_k y_k`. The p-IRT estimate keeps the
    observed anchor results and fills every other item with
    :math:`\\sigma(a_i(\\hat\\theta - b_i))`.

    Parameters
    ----------
    correct_on_anchors : numpy.ndarray of bool
        ``(anchors,)``, True where the model answered correctly.
    anchors : numpy.ndarray of int
        ``(anchors,)`` item indices from :func:`select_anchor_items`.
    weights : numpy.ndarray
        ``(anchors,)`` cluster fractions, summing to 1.
    discrimination : numpy.ndarray
        ``(items,)`` discriminations ``a``.
    difficulty : numpy.ndarray
        ``(items,)`` difficulties ``b``.

    Returns
    -------
    TinyBenchmarkEstimate
        Both accuracy estimates and the estimated ability.
    """
    y = correct_on_anchors.astype(np.float64)
    theta = estimate_ability(correct_on_anchors, discrimination[anchors], difficulty[anchors])
    p = sigmoid(discrimination * (theta - difficulty))
    p[anchors] = y
    return TinyBenchmarkEstimate(float(weights @ y), float(p.mean()), theta)
