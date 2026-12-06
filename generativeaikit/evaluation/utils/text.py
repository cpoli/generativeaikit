"""Word tokenization and passage sampling for the text metrics."""

from __future__ import annotations

import re

import numpy as np

from generativeaikit import _validation as v

__all__ = ["passages", "words"]

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def words(text: str) -> list[str]:
    """Lower-case word tokens: letters with an optional apostrophe part.

    >>> words("O Romeo, Romeo! wherefore art thou Romeo?")[:3]
    ['o', 'romeo', 'romeo']
    """
    return _WORD.findall(text.lower())


def passages(text: str, n: int, length: int, seed: int) -> list[str]:
    """``n`` non-overlapping passages of ``length`` characters at random offsets.

    >>> passages("abcdefghij", 2, 5, seed=0)
    ['abcde', 'fghij']
    """
    v.integer(n, "n", 1)
    v.integer(length, "length", 1)
    v.seed(seed)
    slots = len(text) // length
    if n > slots:
        raise ValueError("text too short for that many passages")
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.choice(slots, size=n, replace=False)) * length
    return [text[s : s + length] for s in starts]
