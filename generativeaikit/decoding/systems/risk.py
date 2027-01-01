"""Minimum Bayes risk decoding: the candidate with the best expected utility, not probability.

The most probable sequence can be unlike everything else the model says. Minimum Bayes
risk decoding (Kumar and Byrne, 2004) instead compares candidates with samples from the
model under a utility, and returns the one that agrees best with them on average.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import FloatArray, IntArray, MBRResult

__all__ = [
    "Utility",
    "mbr_decode",
    "ngram_f1",
]

Utility = Callable[[IntArray, IntArray], float]
"""``(hypothesis, reference) -> utility``, larger is better."""


def ngram_f1(hypothesis: IntArray, reference: IntArray, n: int = 1) -> float:
    """F1 overlap of the n-grams of two sequences, a small stand-in for BLEU.

    Parameters
    ----------
    hypothesis : numpy.ndarray
        1-D array of token ids.
    reference : numpy.ndarray
        1-D array of token ids.
    n : int
        Length of the n-grams, at least 1.

    Returns
    -------
    float
        Twice the shared n-grams, counted with multiplicity, over the n-grams of both, in
        ``[0, 1]``; ``0.0`` if neither sequence has an n-gram.

    Examples
    --------
    >>> ngram_f1(np.array([1, 2, 3, 3]), np.array([3, 1, 4, 4]))
    0.5
    """
    _validation.array(hypothesis, "hypothesis", ndim=1, kind="iu")
    _validation.array(reference, "reference", ndim=1, kind="iu")
    _validation.integer(n, "n", minimum=1)
    a, b = (
        Counter(tuple(x[i : i + n].tolist()) for i in range(len(x) - n + 1))
        for x in (hypothesis, reference)
    )
    total = a.total() + b.total()
    return 2 * (a & b).total() / total if total else 0.0


def mbr_decode(
    references: Sequence[IntArray],
    utility: Utility = ngram_f1,
    *,
    candidates: Sequence[IntArray] | None = None,
    weights: FloatArray | None = None,
) -> MBRResult:
    """Minimum Bayes risk decoding (Kumar and Byrne, 2004; Eikema and Aziz, 2020).

    .. math::

       \\hat y = \\arg\\max_{h \\in \\mathcal{H}} \\sum_r w_r\\, u(h, r)
       \\approx \\arg\\max_{h \\in \\mathcal{H}} \\mathbb{E}_{y \\sim p}\\, u(h, y).

    With samples from the model as ``references`` and equal weights this is the Monte Carlo
    estimate. With every sequence and its probability as weight it is exact. The cost is one
    utility per candidate and reference.

    Parameters
    ----------
    references : sequence of numpy.ndarray
        1-D id arrays standing for the model's distribution, at least one.
    utility : callable
        ``(hypothesis, reference) -> float``, larger is better; :func:`ngram_f1` by default.
    candidates : sequence of numpy.ndarray, optional
        The hypotheses to choose from; by default the references themselves.
    weights : numpy.ndarray, optional
        Non-negative weight of each reference, normalised here; equal by default.

    Returns
    -------
    MBRResult
        The chosen candidate and every candidate's expected utility. Ties go to the first.

    Examples
    --------
    >>> samples = [np.array(s) for s in ([7, 8, 9], [1, 2, 3], [1, 2, 4], [1, 5, 3])]
    >>> mbr_decode(samples).best.tolist()
    [1, 2, 3]
    """
    pool = references if candidates is None else candidates
    if len(references) == 0 or len(pool) == 0:
        raise ValueError("need at least one reference and one candidate")
    w = np.ones(len(references)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(references),) or np.any(w < 0) or not w.sum() > 0:
        raise ValueError("weights must be non-negative, one per reference, with a positive sum")
    w = w / w.sum()
    expected = np.array(
        [sum(p * utility(h, r) for p, r in zip(w, references, strict=True)) for h in pool]
    )
    i = int(np.argmax(expected))
    return MBRResult(pool[i], i, expected)
