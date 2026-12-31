"""Testing with concept activation vectors (TCAV, Kim et al. 2018).

A *concept* is given by example inputs, not by a feature of the model. Its CAV is the
normal of a linear classifier separating the concept's activations from random ones at
some layer; the TCAV score of a class is the fraction of that class's inputs whose logit
increases along the CAV. A score means something only if it differs from the scores of
CAVs trained on random splits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, TCAVResult
from generativeaikit.interpretability.utils.models import class_logit

__all__ = ["concept_activation_vector", "directional_derivatives", "tcav", "tcav_score"]

Head = Callable[[nn.Tensor], nn.Tensor]


def concept_activation_vector(
    concept: FloatArray,
    random: FloatArray,
    steps: int = 300,
    lr: float = 0.5,
    l2: float = 1e-3,
) -> FloatArray:
    """The unit normal of a logistic regression from ``random`` (0) to ``concept`` (1).

    Parameters
    ----------
    concept : numpy.ndarray
        ``(n, d)`` activations of the concept's examples at one layer.
    random : numpy.ndarray
        ``(m, d)`` activations of random examples at the same layer.
    steps : int, default 300
        Gradient-descent steps.
    lr : float, default 0.5
        Learning rate.
    l2 : float, default 0.001
        Weight of the squared-norm penalty.

    Returns
    -------
    numpy.ndarray
        ``(d,)`` unit vector pointing towards the concept.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> v = concept_activation_vector(rng.normal(size=(20, 2)) + [3, 0], rng.normal(size=(20, 2)))
    >>> bool(v[0] > 0.9)
    True
    """
    _validation.integer(steps, "steps", minimum=1)
    x = np.vstack([np.asarray(concept, float), np.asarray(random, float)])
    y = np.r_[np.ones(len(concept)), np.zeros(len(random))]
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-8
    xs = (x - mean) / std
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(xs @ w + b)))
        w -= lr * (xs.T @ (p - y) / len(y) + l2 * w)
        b -= lr * float(np.mean(p - y))
    v = w / std
    out: FloatArray = v / np.linalg.norm(v)
    return out


def directional_derivatives(
    head: Head, activations: FloatArray, target: int, cav: FloatArray
) -> FloatArray:
    """``grad_h logit[target] . cav`` at each row of ``activations``.

    ``head`` maps the layer's activations to logits (see
    :func:`~generativeaikit.interpretability.utils.models.mlp_head`).

    Parameters
    ----------
    head : callable
        Maps ``(n, d)`` activations to ``(n, c)`` logits (see
        :func:`~generativeaikit.interpretability.utils.models.mlp_head`).
    activations : numpy.ndarray
        ``(n, d)`` activations at the layer.
    target : int
        The class whose logit is differentiated.
    cav : numpy.ndarray
        ``(d,)`` concept direction.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` derivatives.
    """
    h = nn.Tensor(np.asarray(activations, dtype=float), requires_grad=True)
    class_logit(head(h), target).backward()
    assert h.grad is not None
    out: FloatArray = h.grad @ np.asarray(cav, dtype=float)
    return out


def tcav_score(head: Head, activations: FloatArray, target: int, cav: FloatArray) -> float:
    """The fraction of rows whose target logit increases along ``cav``.

    Parameters
    ----------
    head, activations, target, cav
        As for :func:`directional_derivatives`.

    Returns
    -------
    float
        From 0 to 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> head = nn.Linear(2, 2, rng=0)
    >>> s = tcav_score(head, np.ones((4, 2)), 0, head.weight.data[:, 0])
    >>> s
    1.0
    """
    return float(np.mean(directional_derivatives(head, activations, target, cav) > 0))


def tcav(
    head: Head,
    activations: FloatArray,
    target: int,
    concept: FloatArray,
    randoms: Sequence[FloatArray],
) -> TCAVResult:
    """TCAV of one concept against several random sets, with the random-vs-random null.

    Parameters
    ----------
    head, activations, target
        As for :func:`directional_derivatives`; ``activations`` are the class's inputs at the
        layer.
    concept : numpy.ndarray
        ``(m, d)`` activations of the concept's examples at the layer.
    randoms : sequence of numpy.ndarray
        At least two ``(m, d)`` sets of random examples' activations.

    Returns
    -------
    TCAVResult
        ``scores`` from ``concept`` vs each random set and ``null`` from each random set
        vs the next.

    Raises
    ------
    ValueError
        If there are fewer than two random sets.
    """
    if len(randoms) < 2:
        raise ValueError("TCAV needs at least two random sets")
    scores = [
        tcav_score(head, activations, target, concept_activation_vector(concept, r))
        for r in randoms
    ]
    null = [
        tcav_score(
            head,
            activations,
            target,
            concept_activation_vector(randoms[i], randoms[(i + 1) % len(randoms)]),
        )
        for i in range(len(randoms))
    ]
    return TCAVResult(scores=np.array(scores), null=np.array(null))
