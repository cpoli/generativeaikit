"""Emergent abilities, and the metric choices that make them look sudden.

Wei et al. (2022) plotted exact-match accuracy against model size and saw abilities
appear abruptly. Schaeffer, Miranda and Koyejo (2023) argued that much of the jump is in
the metric: if each of ``L`` answer tokens is right with a probability ``p`` that improves
smoothly with scale, exact match is about ``p^L``, which stays near zero and then shoots
up. Scoring the same models by per-token log-likelihood shows the smooth curve underneath.

Both metrics here come from one teacher-forced pass: an answer is an exact match under
greedy decoding exactly when every answer token is the argmax given the correct prefix.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import AnswerScores, FloatArray

__all__ = [
    "exact_match",
    "score_answers",
    "token_accuracy",
    "token_log_likelihood",
    "train_arithmetic",
]

_PAD = -1


def _answer_targets(problems: datasets.ArithmeticProblems) -> tuple[np.ndarray, np.ndarray]:
    x = problems.tokens[:, :-1].astype(np.int64)
    y = np.where(problems.mask[:, 1:], problems.tokens[:, 1:], _PAD).astype(np.int64)
    return x, y


def train_arithmetic(
    problems: datasets.ArithmeticProblems,
    d_model: int,
    steps: int,
    *,
    n_layers: int = 2,
    n_heads: int = 2,
    batch: int = 64,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TinyGPT:
    """Train a :class:`~generativeaikit.neural.TinyGPT` to complete ``problems``' answers.

    The loss is the cross-entropy on answer tokens only (the prompt is given), averaged
    over a random batch of problems per step, with AdamW and a cosine schedule.

    Parameters
    ----------
    problems : ``generativeaikit.datasets.ArithmeticProblems``
        The training problems.
    d_model : int
        Width of the model.
    steps : int
        Optimiser steps.
    n_layers, n_heads, batch : int
        Depth, attention heads and problems per step.
    lr : float
        Peak learning rate.
    seed : int
        Seeds the initialisation and the batches.

    Returns
    -------
    generativeaikit.neural.TinyGPT

    Examples
    --------
    >>> p = datasets.arithmetic(64, 1, seed=0)
    >>> m = train_arithmetic(p, 8, 5)
    >>> m.config.context
    6
    """
    integer(steps, "steps", minimum=1)
    integer(batch, "batch", minimum=1)
    positive(lr, "lr")
    check_seed(seed)
    x, y = _answer_targets(problems)
    model = nn.TinyGPT(
        len(datasets.ARITHMETIC_CHARS), d_model, n_layers, n_heads, x.shape[1], seed=seed
    )
    opt = nn.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

    def draw(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        idx = rng.integers(0, x.shape[0], batch)
        return x[idx], y[idx]

    def loss(m: nn.Module, b: tuple[np.ndarray, np.ndarray]) -> nn.Tensor:
        logits = m(b[0])
        return nn.cross_entropy(logits, b[1], ignore_index=_PAD)

    warmup = min(100, max(1, steps // 10))
    nn.train(
        model,
        draw,
        loss,
        opt,
        steps,
        seed=seed,
        log_every=steps,
        schedule=lambda s: nn.cosine(s, lr, steps, warmup=warmup, min_lr=lr / 10),
        clip=1.0,
    )
    return model


def score_answers(model: nn.TinyGPT, problems: datasets.ArithmeticProblems) -> AnswerScores:
    """Teacher-force ``problems`` through ``model`` and score every answer token.

    Parameters
    ----------
    model : generativeaikit.neural.TinyGPT
        A model from :func:`train_arithmetic`.
    problems : ``generativeaikit.datasets.ArithmeticProblems``
        The problems to score.

    Returns
    -------
    generativeaikit.scaling.core.base.AnswerScores

    Examples
    --------
    >>> p = datasets.arithmetic(8, 1, seed=0)
    >>> s = score_answers(train_arithmetic(p, 8, 2), p)
    >>> s.prob.shape == s.mask.shape == (8, 6)
    True
    """
    x, y = _answer_targets(problems)
    mask = y != _PAD
    with nn.no_grad():
        logp = np.concatenate(
            [model(x[i : i + 256]).log_softmax(-1).data for i in range(0, x.shape[0], 256)]
        )
    target = np.where(mask, y, 0)
    picked = np.take_along_axis(logp, target[..., None], -1)[..., 0]
    correct = (logp.argmax(-1) == target) & mask
    return AnswerScores(np.where(mask, np.exp(picked), 1.0), correct, mask)


def exact_match(scores: AnswerScores) -> float:
    """Fraction of problems whose every answer token is the argmax: greedy exact match.

    Parameters
    ----------
    scores : AnswerScores
        Teacher-forced scores of ``n`` problems.

    Returns
    -------
    float
        Fraction in ``[0, 1]``.

    Examples
    --------
    >>> m = np.array([[True, True], [True, False]])
    >>> s = AnswerScores(np.ones((2, 2)), np.array([[True, True], [False, False]]), m)
    >>> exact_match(s)
    0.5
    """
    return float(np.mean(np.all(scores.correct | ~scores.mask, axis=1)))


def token_accuracy(scores: AnswerScores) -> float:
    """Fraction of answer tokens that are the argmax: a partial-credit metric.

    Parameters
    ----------
    scores : AnswerScores
        Teacher-forced scores of ``n`` problems.

    Returns
    -------
    float
        Fraction in ``[0, 1]``, over the answer tokens of all problems together.

    Examples
    --------
    >>> m = np.array([[True, True], [True, False]])
    >>> s = AnswerScores(np.ones((2, 2)), np.array([[True, False], [True, False]]), m)
    >>> round(token_accuracy(s), 4)
    0.6667
    """
    return float(scores.correct[scores.mask].mean())


def token_log_likelihood(scores: AnswerScores) -> FloatArray:
    """Mean log-probability of the correct answer token, per problem: a smooth metric.

    Parameters
    ----------
    scores : AnswerScores
        Teacher-forced scores of ``n`` problems.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` mean log-probabilities in nats, at most 0.

    Examples
    --------
    >>> s = AnswerScores(np.array([[1.0, np.e**-2]]), np.ones((1, 2), bool), np.ones((1, 2), bool))
    >>> token_log_likelihood(s).tolist()
    [-1.0]
    """
    logp = np.where(scores.mask, np.log(np.maximum(scores.prob, 1e-300)), 0.0)
    return np.asarray(logp.sum(axis=1) / scores.mask.sum(axis=1))
