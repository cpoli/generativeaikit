"""Paired bootstrap tests for corpus metrics such as BLEU.

P. Koehn, "Statistical significance tests for machine translation evaluation", *EMNLP*
(2004), 388.
B. Efron, "Bootstrap methods: another look at the jackknife", *Annals of Statistics* 7, 1
(1979).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import BootstrapComparison
from generativeaikit.evaluation.systems.overlap import modified_precision

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray

__all__ = [
    "bleu_from_statistics",
    "bleu_statistics",
    "corrupt_sentences",
    "paired_bootstrap",
]


def bleu_statistics(
    candidates: Sequence[Sequence[str]], references: Sequence[Sequence[str]], max_n: int = 4
) -> FloatArray:
    """Per-sentence counts whose sums determine corpus BLEU.

    BLEU is not a mean over sentences, but it depends on the corpus only through these
    sums, so a resampled test set needs no new n-gram counting.

    Parameters
    ----------
    candidates : sequence of sequence of str
        Tokens of each translation.
    references : sequence of sequence of str
        Tokens of the one reference for each translation.
    max_n : int, default 4
        Longest n-gram.

    Returns
    -------
    numpy.ndarray
        ``(sentences, 2 * max_n + 2)``: clipped matches for each n, n-gram totals for
        each n, candidate length and reference length.

    Examples
    --------
    >>> bleu_statistics([["a", "b"]], [["a", "c"]], max_n=1)
    array([[1., 2., 2., 2.]])
    """
    v.integer(max_n, "max_n", 1)
    if len(candidates) != len(references) or not candidates:
        raise ValueError("candidates and references must have the same non-zero length")
    rows = []
    for cand, ref in zip(candidates, references, strict=True):
        pairs = [modified_precision(cand, [ref], n) for n in range(1, max_n + 1)]
        rows.append([*(m for m, _ in pairs), *(t for _, t in pairs), len(cand), len(ref)])
    return np.array(rows, dtype=np.float64)


def bleu_from_statistics(totals: FloatArray) -> FloatArray:
    """Corpus BLEU from summed counts, for many resampled corpora at once.

    Parameters
    ----------
    totals : numpy.ndarray
        ``(..., 2 * max_n + 2)`` sums of :func:`bleu_statistics` over a corpus.

    Returns
    -------
    numpy.ndarray
        ``(...)`` BLEU scores from 0 to 1, without smoothing.

    Examples
    --------
    >>> stats = bleu_statistics([["a", "b"]], [["a", "b"]], max_n=2)
    >>> float(bleu_from_statistics(stats.sum(0)))
    1.0
    """
    totals = np.asarray(totals, dtype=np.float64)
    n = (totals.shape[-1] - 2) // 2
    match, total = totals[..., :n], totals[..., n : 2 * n]
    cand, ref = totals[..., -2], totals[..., -1]
    ok = (match > 0).all(-1)
    logs = np.log(np.where(match > 0, match, 1.0) / np.maximum(total, 1.0)).mean(-1)
    brevity = np.minimum(0.0, 1.0 - ref / np.maximum(cand, 1.0))
    return np.asarray(np.where(ok, np.exp(logs + brevity), 0.0))


def paired_bootstrap(
    first: FloatArray,
    second: FloatArray,
    metric: Callable[[FloatArray], FloatArray],
    samples: int,
    seed: int,
    level: float = 0.95,
) -> BootstrapComparison:
    """Would the first system still win on another test set?

    Draw sentences with replacement until the new test set is as long as the old one,
    score both systems on the *same* sentences, and repeat. Pairing removes the
    variation that comes from some sentences being harder for both.

    Parameters
    ----------
    first : numpy.ndarray
        ``(n, k)`` per-sentence statistics of the first system.
    second : numpy.ndarray
        ``(n, k)`` statistics of the second system on the same sentences.
    metric : callable
        Maps ``(..., k)`` summed statistics to scores where higher is better, for
        example :func:`bleu_from_statistics`.
    samples : int
        Number of resampled test sets.
    seed : int
        Seed of the random generator.
    level : float, default 0.95
        Coverage of the percentile interval.

    Returns
    -------
    BootstrapComparison
        The measured difference, its interval and how often the first system won.

    Examples
    --------
    >>> better, worse = np.full((20, 1), 2.0), np.full((20, 1), 1.0)
    >>> paired_bootstrap(better, worse, lambda s: s[..., 0], samples=100, seed=0).win_rate
    1.0
    """
    v.array(first, "first", ndim=2, kind="f")
    v.array(second, "second", shape=(len(first), first.shape[1]), kind="f")
    v.integer(samples, "samples", 1)
    v.probability(level, "level")
    tail = (1 - level) / 2
    v.seed(seed)
    rng = np.random.default_rng(seed)
    n = len(first)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=samples).astype(np.float64)
    diffs = metric(weights @ first) - metric(weights @ second)
    low, high = np.quantile(diffs, [tail, 1 - tail])
    return BootstrapComparison(
        difference=float(metric(first.sum(0)) - metric(second.sum(0))),
        interval=(float(low), float(high)),
        win_rate=float((diffs > 0).mean()),
        differences=diffs,
    )


def corrupt_sentences(
    sentences: Sequence[Sequence[str]], rate: float, seed: int
) -> list[list[str]]:
    """Replace random words, as a stand-in for a translation system.

    Parameters
    ----------
    sentences : sequence of sequence of str
        Tokens of the reference sentences.
    rate : float
        Probability of replacing each word by one drawn from all the sentences.
    seed : int
        Seed of the random generator.

    Returns
    -------
    list of list of str
        The sentences with mistakes, at their original lengths.

    Examples
    --------
    >>> corrupt_sentences([["to", "be"]], rate=0.0, seed=0)
    [['to', 'be']]
    """
    v.probability(rate, "rate")
    v.seed(seed)
    rng = np.random.default_rng(seed)
    pool = [w for s in sentences for w in s]
    return [
        [pool[rng.integers(len(pool))] if rng.random() < rate else w for w in s] for s in sentences
    ]
