"""Test-time compute: sampling many answers and choosing among them.

A model that is right on a problem with probability ``p`` per sample solves it within
``k`` samples with probability ``1 - (1 - p)^k`` if a verifier picks the right one
(pass@k), and with a majority vote if its right answer is its most common one. Snell et
al. (2024) asked when such test-time compute beats a bigger model at matched FLOPs; here
the verifier is ``generativeaikit.datasets.verify``, exact for arithmetic.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import numpy.typing as npt

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import BoolArray, FloatArray

__all__ = [
    "best_of_n_accuracy",
    "majority_vote_accuracy",
    "pass_at_k",
    "sample_answers",
]

_STOP = datasets.ARITHMETIC_CHARS.index(".")


def sample_answers(
    model: nn.TinyGPT,
    problems: datasets.ArithmeticProblems,
    k: int,
    *,
    temperature: float = 1.0,
    max_tokens: int | None = None,
    seed: int = 0,
) -> tuple[npt.NDArray[np.str_], FloatArray]:
    """Sample ``k`` answers per problem, batched over all problems and samples.

    Generation stops at ``.``; problems are grouped by prompt length so every batch is
    rectangular.

    Parameters
    ----------
    model : generativeaikit.neural.TinyGPT
        A model from :func:`~generativeaikit.scaling.train_arithmetic`.
    problems : ``generativeaikit.datasets.ArithmeticProblems``
        The prompts.
    k : int
        Samples per problem.
    temperature : float
        Softmax temperature.
    max_tokens : int, optional
        Longest answer; defaults to the rest of the padded problem row.
    seed : int
        Seeds the sampling.

    Returns
    -------
    tuple
        ``(answers, logprob)``, both ``(n, k)``: the answer strings (with their ``.``
        when one was produced) and their total log-probabilities under the model.

    Examples
    --------
    >>> p = datasets.arithmetic(4, 1, seed=0)
    >>> from generativeaikit.scaling import train_arithmetic
    >>> answers, logp = sample_answers(train_arithmetic(p, 8, 2), p, 3)
    >>> answers.shape, bool(np.all(logp <= 0))
    ((4, 3), True)
    """
    integer(k, "k", minimum=1)
    positive(temperature, "temperature")
    check_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(problems.problems)
    width = problems.tokens.shape[1]
    lengths = np.array([len(q) for q in problems.problems])
    answers = np.empty((n, k), dtype=object)
    logprob = np.zeros((n, k))
    chars = np.array(list(datasets.ARITHMETIC_CHARS))
    for length in np.unique(lengths):
        rows = np.flatnonzero(lengths == length)
        budget = width - length if max_tokens is None else max_tokens
        seq = np.repeat(problems.tokens[rows, :length].astype(np.int64), k, axis=0)
        done = np.zeros(seq.shape[0], dtype=bool)
        total = np.zeros(seq.shape[0])
        out = np.full((seq.shape[0], budget), -1, dtype=np.int64)
        with nn.no_grad():
            for t in range(budget):
                logits = model(seq[:, -model.config.context :]).data[:, -1] / temperature
                logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
                cdf = np.cumsum(np.exp(logp), axis=1)
                u = rng.uniform(size=(seq.shape[0], 1)) * cdf[:, -1:]
                tok = np.minimum((cdf < u).sum(axis=1), logp.shape[1] - 1)
                live = ~done
                total[live] += logp[live, tok[live]]
                out[live, t] = tok[live]
                done |= tok == _STOP
                seq = np.hstack([seq, tok[:, None]])
        text = ["".join(chars[r[r >= 0]]) for r in out]
        answers[rows] = np.array(text, dtype=object).reshape(rows.size, k)
        logprob[rows] = total.reshape(rows.size, k)
    return answers.astype(np.str_), logprob


def pass_at_k(n: int, c: npt.ArrayLike, k: int) -> FloatArray:
    """Unbiased pass@k from ``c`` correct among ``n`` samples: ``1 - C(n-c, k) / C(n, k)``.

    Computed as a running product to stay exact for large ``n``.

    Parameters
    ----------
    n : int
        Samples drawn per problem.
    c : array_like
        Correct samples of each problem, in ``[0, n]``, of any shape.
    k : int
        Attempts allowed, at most ``n``.

    Returns
    -------
    numpy.ndarray
        Probability that at least one of ``k`` samples is correct, the shape of ``c``.

    Raises
    ------
    ValueError
        If ``k > n`` or any ``c`` is outside ``[0, n]``.

    References
    ----------
    Chen, M. et al. (2021). Evaluating large language models trained on code.
    arXiv:2107.03374, eq. 1.

    Examples
    --------
    >>> np.round(pass_at_k(10, [0, 1, 10], 1), 6).tolist()
    [0.0, 0.1, 1.0]
    >>> round(float(pass_at_k(4, 2, 2)), 6)
    0.833333
    """
    integer(n, "n", minimum=1)
    integer(k, "k", minimum=1)
    if k > n:
        raise ValueError("k must not exceed n")
    c = np.asarray(c, dtype=np.int64)
    if np.any(c < 0) or np.any(c > n):
        raise ValueError("c must lie in [0, n]")
    fail = np.ones(c.shape, dtype=np.float64).ravel()
    for j, cj in enumerate(c.ravel()):
        if n - cj < k:
            fail[j] = 0.0
        else:
            m = np.arange(n - cj + 1, n + 1, dtype=np.float64)
            fail[j] = float(np.prod(1.0 - k / m))
    return np.asarray(1.0 - fail).reshape(c.shape)


def _blocks(k_total: int, k: int) -> list[slice]:
    if not 1 <= k <= k_total:
        raise ValueError("k must lie in [1, samples per problem]")
    return [slice(i, i + k) for i in range(0, k_total - k + 1, k)]


def majority_vote_accuracy(answers: npt.ArrayLike, correct: npt.ArrayLike, k: int) -> float:
    """Accuracy of the most common of ``k`` answers, averaged over disjoint blocks of ``k``.

    Ties go to the answer sampled first.

    Parameters
    ----------
    answers : array_like
        ``(n, K)`` sampled answers: ``K`` samples of each of ``n`` problems.
    correct : array_like
        ``(n, K)`` booleans, whether each sample is correct.
    k : int
        Votes per block, in ``[1, K]``. Samples left over after the last full block are
        not used.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``k`` is outside ``[1, K]``.

    Examples
    --------
    >>> a = np.array([["1.", "2.", "2.", "3."]])
    >>> ok = a == "2."
    >>> majority_vote_accuracy(a, ok, 3), majority_vote_accuracy(a, ok, 1)
    (1.0, 0.5)
    """
    A = np.asarray(answers)
    ok = np.asarray(correct, dtype=bool)
    hits = []
    for s in _blocks(A.shape[1], k):
        for row, flags in zip(A[:, s], ok[:, s], strict=True):
            top = Counter(row.tolist()).most_common(1)[0][0]
            hits.append(bool(flags[row.tolist().index(top)]))
    return float(np.mean(hits))


def best_of_n_accuracy(correct: npt.ArrayLike, scores: npt.ArrayLike, k: int) -> float:
    """Accuracy of the highest-scoring of ``k`` answers, averaged over disjoint blocks.

    ``scores`` is any verifier or reward; the model's own log-probability is the
    simplest.

    Parameters
    ----------
    correct : array_like
        ``(n, K)`` booleans: whether each of ``K`` samples of ``n`` problems is correct.
    scores : array_like
        ``(n, K)`` score of each sample; higher is better.
    k : int
        Samples per block, in ``[1, K]``. Samples left over after the last full block are
        not used.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``k`` is outside ``[1, K]``.

    Examples
    --------
    >>> ok = np.array([[False, True, False, True]])
    >>> best_of_n_accuracy(ok, np.array([[1.0, 0.0, 2.0, 3.0]]), 2)
    0.5
    """
    ok = np.asarray(correct, dtype=bool)
    sc = np.asarray(scores, dtype=np.float64)
    hits: list[BoolArray] = []
    for s in _blocks(ok.shape[1], k):
        pick = sc[:, s].argmax(axis=1)
        hits.append(ok[:, s][np.arange(ok.shape[0]), pick])
    return float(np.mean(hits))
