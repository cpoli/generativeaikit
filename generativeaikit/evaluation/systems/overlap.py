"""N-gram overlap metrics: BLEU and ROUGE.

K. Papineni, S. Roukos, T. Ward and W.-J. Zhu, "BLEU: a method for automatic
evaluation of machine translation", *ACL* (2002).
C.-Y. Lin, "ROUGE: a package for automatic evaluation of summaries", *Text
Summarization Branches Out, ACL workshop* (2004).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import BleuScore, RougeScore

__all__ = [
    "bleu",
    "lcs_length",
    "modified_precision",
    "ngram_counts",
    "rouge_l",
    "rouge_n",
]

Tokens = Sequence[str]


def ngram_counts(tokens: Tokens, n: int) -> Counter[tuple[str, ...]]:
    """Count the ``n``-grams of a token sequence.

    Parameters
    ----------
    tokens : sequence of str
        The tokens.
    n : int
        Length of the n-grams.

    Returns
    -------
    collections.Counter
        Count of each n-gram, keyed by a tuple of ``n`` tokens.

    Examples
    --------
    >>> ngram_counts("a b a b".split(), 2)[("a", "b")]
    2
    """
    v.integer(n, "n", 1)
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def modified_precision(candidate: Tokens, references: Sequence[Tokens], n: int) -> tuple[int, int]:
    """Clipped ``n``-gram matches and the candidate's ``n``-gram total.

    Each candidate ``n``-gram counts at most as often as it appears in any single
    reference, so repeating a common word cannot inflate the score.

    Parameters
    ----------
    candidate : sequence of str
        Tokens of the text to score.
    references : sequence of sequence of str
        Tokens of each reference.
    n : int
        Length of the n-grams.

    Returns
    -------
    tuple of int
        The clipped matches and the total.

    Examples
    --------
    >>> modified_precision(["the"] * 7, ["the cat is on the mat".split()], 1)
    (2, 7)
    """
    cand = ngram_counts(candidate, n)
    best: Counter[tuple[str, ...]] = Counter()
    for ref in references:
        best |= ngram_counts(ref, n)
    clipped = sum(min(c, best[g]) for g, c in cand.items())
    return clipped, sum(cand.values())


def bleu(
    candidates: Sequence[Tokens],
    references: Sequence[Sequence[Tokens]],
    max_n: int = 4,
    smooth: bool = False,
) -> BleuScore:
    """Corpus BLEU: :math:`\\mathrm{BP} \\cdot \\exp(\\frac1N \\sum_n \\log p_n)`.

    Matches and totals are summed over the corpus before dividing. The brevity
    penalty is :math:`\\min(1, e^{1 - r/c})`, with :math:`r` the summed length of
    the reference closest in length to each candidate. ``smooth`` adds one to the
    matches and totals of every order above one (Lin and Och, 2004).

    Parameters
    ----------
    candidates : sequence of sequence of str
        Tokens of each candidate.
    references : sequence of sequence of sequence of str
        For each candidate, the tokens of one or more references.
    max_n : int, default 4
        Longest n-gram counted.
    smooth : bool, default False
        Whether to smooth the higher orders.

    Returns
    -------
    BleuScore
        The score from 0 to 1, with its precisions and brevity penalty. Without
        smoothing it is 0 as soon as one order has no match.

    Examples
    --------
    >>> ref = "the cat sat on the mat".split()
    >>> bleu([ref], [[ref]]).score
    1.0
    """
    v.integer(max_n, "max_n", 1)
    if len(candidates) != len(references):
        raise ValueError("candidates and references need the same number of entries")
    if not candidates:
        raise ValueError("the corpus is empty")
    matches = np.zeros(max_n)
    totals = np.zeros(max_n)
    c_len = r_len = 0
    for cand, refs in zip(candidates, references, strict=True):
        if not refs:
            raise ValueError("every candidate needs at least one reference")
        for n in range(1, max_n + 1):
            m, t = modified_precision(cand, refs, n)
            matches[n - 1] += m
            totals[n - 1] += t
        c_len += len(cand)
        r_len += min((abs(len(r) - len(cand)), len(r)) for r in refs)[1]
    if smooth:
        matches[1:] += 1
        totals[1:] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        precisions = np.where(totals > 0, matches / np.maximum(totals, 1), 0.0)
    bp = 1.0 if c_len > r_len else float(np.exp(1 - r_len / c_len)) if c_len else 0.0
    if (precisions == 0).any():
        score = 0.0
    else:
        score = bp * float(np.exp(np.log(precisions).mean()))
    return BleuScore(score, precisions, bp, c_len, r_len)


def _prf(overlap: float, n_cand: int, n_ref: int, beta: float = 1.0) -> RougeScore:
    p = overlap / n_cand if n_cand else 0.0
    r = overlap / n_ref if n_ref else 0.0
    f = (1 + beta**2) * p * r / (r + beta**2 * p) if p and r else 0.0
    return RougeScore(p, r, f)


def rouge_n(candidate: Tokens, reference: Tokens, n: int = 2) -> RougeScore:
    """ROUGE-N: clipped ``n``-gram overlap over the reference (recall) and candidate.

    Parameters
    ----------
    candidate : sequence of str
        Tokens of the text to score.
    reference : sequence of str
        Tokens of the reference.
    n : int, default 2
        Length of the n-grams.

    Returns
    -------
    RougeScore
        Precision, recall and F-measure.

    Examples
    --------
    >>> rouge_n("the cat sat".split(), "the cat ran".split(), 1).recall  # doctest: +ELLIPSIS
    0.666...
    """
    cand, ref = ngram_counts(candidate, n), ngram_counts(reference, n)
    overlap = sum((cand & ref).values())
    return _prf(overlap, sum(cand.values()), sum(ref.values()))


def lcs_length(a: Tokens, b: Tokens) -> int:
    """Length of the longest common subsequence, by dynamic programming.

    Parameters
    ----------
    a : sequence of str
        First token sequence.
    b : sequence of str
        Second token sequence.

    Returns
    -------
    int
        The length, in tokens.

    Examples
    --------
    >>> lcs_length("police killed the gunman".split(), "police kill the gunman".split())
    3
    """
    row = np.zeros(len(b) + 1, dtype=np.int64)
    for x in a:
        prev = 0
        for j, y in enumerate(b, start=1):
            prev, row[j] = int(row[j]), prev + 1 if x == y else max(int(row[j]), int(row[j - 1]))
    return int(row[-1])


def rouge_l(candidate: Tokens, reference: Tokens, beta: float = 1.0) -> RougeScore:
    """ROUGE-L: LCS-based precision, recall and :math:`F_\\beta`.

    In-sequence matches count without being contiguous, so word order matters but
    gaps do not.

    Parameters
    ----------
    candidate : sequence of str
        Tokens of the text to score.
    reference : sequence of str
        Tokens of the reference.
    beta : float, default 1.0
        Weight of recall relative to precision in the F-measure.

    Returns
    -------
    RougeScore
        Precision, recall and F-measure.
    """
    v.positive(beta, "beta")
    return _prf(lcs_length(candidate, reference), len(candidate), len(reference), beta)
