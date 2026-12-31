"""Levenshtein's edit distance and the word error rate built on it.

V. I. Levenshtein, "Binary codes capable of correcting deletions, insertions, and
reversals", *Soviet Physics Doklady* 10(8), 707-710 (1966).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np

from generativeaikit.evaluation.core.base import EditAlignment, ErrorRate

__all__ = ["character_error_rate", "levenshtein", "word_error_rate"]


def levenshtein(reference: Sequence[Hashable], hypothesis: Sequence[Hashable]) -> EditAlignment:
    """Align ``hypothesis`` to ``reference`` with unit-cost edits.

    The dynamic programme fills :math:`D_{ij} = \\min(D_{i-1,j} + 1, D_{i,j-1} + 1,
    D_{i-1,j-1} + [r_i \\ne h_j])` and backtracks, preferring a match or substitution,
    then a deletion, then an insertion.

    Parameters
    ----------
    reference, hypothesis
        Sequences of hashable tokens: a string compares characters, a list of
        strings compares words.

    Returns
    -------
    EditAlignment
        The distance, the edit counts and the operation codes.

    Examples
    --------
    >>> levenshtein("kitten", "sitting").distance
    3
    >>> "".join(levenshtein("flaw", "lawn").operations)
    'D===I'
    """
    n, m = len(reference), len(hypothesis)
    D = np.zeros((n + 1, m + 1), dtype=np.int64)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + cost)
    ops: list[str] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = reference[i - 1] == hypothesis[j - 1]
            if D[i, j] == D[i - 1, j - 1] + (0 if same else 1):
                ops.append("=" if same else "S")
                i, j = i - 1, j - 1
                continue
        if i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append("D")
            i -= 1
        else:
            ops.append("I")
            j -= 1
    ops.reverse()
    return EditAlignment(
        distance=int(D[n, m]),
        substitutions=ops.count("S"),
        deletions=ops.count("D"),
        insertions=ops.count("I"),
        operations=tuple(ops),
    )


def _error_rate(pairs: list[tuple[Sequence[Hashable], Sequence[Hashable]]]) -> ErrorRate:
    s = d = ins = length = 0
    for ref, hyp in pairs:
        al = levenshtein(ref, hyp)
        s, d, ins, length = (
            s + al.substitutions,
            d + al.deletions,
            ins + al.insertions,
            length + len(ref),
        )
    if length == 0:
        raise ValueError("the references are empty")
    errors = s + d + ins
    return ErrorRate(errors / length, errors, length, s, d, ins)


def _check(references: Sequence[str], hypotheses: Sequence[str]) -> None:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same number of entries")


def word_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> ErrorRate:
    """Corpus word error rate :math:`(S + D + I) / N` over whitespace-split words.

    Edits and reference lengths are summed over the corpus before dividing, as
    speech-recognition scoring tools do.

    Parameters
    ----------
    references : sequence of str
        Correct transcripts.
    hypotheses : sequence of str
        Transcripts to score, one per reference.

    Returns
    -------
    ErrorRate
        The rate and its edit counts. The rate can exceed 1.

    Examples
    --------
    >>> word_error_rate(["the cat sat"], ["the cat sat down"]).rate
    0.3333333333333333
    """
    _check(references, hypotheses)
    return _error_rate(
        [(r.split(), h.split()) for r, h in zip(references, hypotheses, strict=True)]
    )


def character_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> ErrorRate:
    """Corpus character error rate: :func:`word_error_rate` over characters.

    Parameters
    ----------
    references : sequence of str
        Correct transcripts.
    hypotheses : sequence of str
        Transcripts to score, one per reference.

    Returns
    -------
    ErrorRate
        The rate and its edit counts. The rate can exceed 1.

    Examples
    --------
    >>> character_error_rate(["kitten"], ["sitting"]).rate
    0.5
    """
    _check(references, hypotheses)
    return _error_rate(list(zip(references, hypotheses, strict=True)))
