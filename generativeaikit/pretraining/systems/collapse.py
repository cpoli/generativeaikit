"""Model collapse: what happens when each model trains on the previous one's output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import FloatArray, IntArray

__all__ = ["CollapseRun", "DataPolicy", "gaussian_collapse", "ngram_collapse"]

DataPolicy = Literal["replace", "accumulate"]
"""Train on the newest synthetic data only, or on the real data and every generation."""


@dataclass(frozen=True)
class CollapseRun:
    """Bigram models trained generation after generation.

    Attributes
    ----------
    loss : numpy.ndarray
        ``(generations + 1,)`` held-out loss on real text in nats per token; entry 0 is the
        model trained on real text.
    distinct : numpy.ndarray
        ``(generations + 1,)`` number of different bigrams in each training set.
    """

    loss: FloatArray
    distinct: IntArray


def _policy(policy: str) -> None:
    if policy not in get_args(DataPolicy):
        raise ValueError(f"policy must be one of {get_args(DataPolicy)}, not {policy!r}")


def gaussian_collapse(
    n: int,
    generations: int,
    runs: int = 200,
    policy: DataPolicy = "replace",
    seed: int = DEFAULT_SEED,
) -> FloatArray:
    """Variance of a Gaussian refitted by maximum likelihood to its own samples.

    The maximum-likelihood variance of ``n`` samples is low by a factor
    :math:`1 - 1/n` on average, so with ``"replace"`` the errors compound:

    .. math::

       \\mathbb{E}[\\sigma_t^2] = (1 - 1/n)^{t+1} \\sigma^2 .

    Parameters
    ----------
    n
        Samples per generation, at least 2.
    generations
        Number of models trained on synthetic data.
    runs
        Independent repetitions.
    policy
        ``"replace"`` or ``"accumulate"``.
    seed
        Seed of the random draws.

    Returns
    -------
    numpy.ndarray
        ``(runs, generations + 1)`` fitted variances; the true one is 1, and column 0 is
        the fit to real data.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.collapse import gaussian_collapse
    >>> v = gaussian_collapse(10, 20, runs=2000, seed=0).mean(axis=0)
    >>> bool(abs(v[-1] - 0.9**21) < 0.02)
    True
    """
    _validation.integer(n, "n", minimum=2)
    _validation.integer(generations, "generations", minimum=1)
    _validation.integer(runs, "runs", minimum=1)
    _policy(policy)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(runs, n))
    out = [data.var(axis=1)]
    for _ in range(generations):
        fresh = rng.normal(
            data.mean(axis=1, keepdims=True), data.std(axis=1, keepdims=True), size=(runs, n)
        )
        data = fresh if policy == "replace" else np.concatenate([data, fresh], axis=1)
        out.append(data.var(axis=1))
    return np.stack(out, axis=1)


def _counts(ids: IntArray, vocab: int) -> FloatArray:
    pairs = np.bincount(ids[:-1] * vocab + ids[1:], minlength=vocab * vocab)
    return pairs.reshape(vocab, vocab).astype(np.float64)


def _sample(counts: FloatArray, n: int, rng: np.random.Generator) -> IntArray:
    """A chain of ``n`` tokens from the bigram model; a dead end restarts at random."""
    rows = counts.sum(axis=1)
    start = np.cumsum(rows) / rows.sum()
    cdf = np.cumsum(counts, axis=1) / np.maximum(rows, 1.0)[:, None]
    u = rng.random(n)
    out = np.empty(n, dtype=np.int64)
    state = -1
    for i in range(n):
        row = start if state < 0 or rows[state] == 0 else cdf[state]
        state = int(np.searchsorted(row, u[i], side="right"))
        out[i] = state
    return out


def ngram_collapse(
    ids: IntArray,
    heldout: IntArray,
    vocab: int,
    generations: int,
    policy: DataPolicy = "replace",
    smoothing: float = 0.01,
    seed: int = DEFAULT_SEED,
) -> CollapseRun:
    """Train a bigram model on text, then each next one on text the last one wrote.

    Every generation writes as many tokens as ``ids`` has, sampling from its unsmoothed
    counts. A bigram that one generation happens not to write is lost to all later ones,
    so rare events go first. Smoothing only enters the held-out loss.

    Parameters
    ----------
    ids
        1-D real training text.
    heldout
        1-D real text for the loss.
    vocab
        Vocabulary size.
    generations
        Number of models trained on synthetic text.
    policy
        ``"replace"`` or ``"accumulate"``.
    smoothing
        Count added to every bigram when computing the loss.
    seed
        Seed of the random draws.

    Returns
    -------
    CollapseRun
        Held-out loss and number of distinct bigrams, per generation.

    References
    ----------
    I. Shumailov et al., "AI models collapse when trained on recursively generated data",
    *Nature* 631, 755, 2024.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.collapse import ngram_collapse
    >>> ids = np.random.default_rng(0).integers(0, 10, 300)
    >>> run = ngram_collapse(ids, ids, 10, 5, seed=0)
    >>> bool(run.distinct[-1] < run.distinct[0]), bool(run.loss[-1] > run.loss[0])
    (True, True)
    """
    for value, name in [(ids, "ids"), (heldout, "heldout")]:
        _validation.array(value, name, ndim=1, kind="iu")
        if len(value) < 2:
            raise ValueError(f"{name} needs at least 2 tokens")
    _validation.integer(vocab, "vocab", minimum=1)
    _validation.integer(generations, "generations", minimum=1)
    _policy(policy)
    _validation.positive(smoothing, "smoothing")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    real = _counts(heldout, vocab)
    counts = _counts(ids, vocab)
    loss, distinct = [], []
    for generation in range(generations + 1):
        if generation:
            fresh = _counts(_sample(counts, len(ids), rng), vocab)
            counts = fresh if policy == "replace" else counts + fresh
        p = counts + smoothing
        logp = np.log(p / p.sum(axis=1, keepdims=True))
        loss.append(-float((real * logp).sum() / real.sum()))
        distinct.append(int(np.count_nonzero(counts)))
    return CollapseRun(np.array(loss), np.array(distinct))
