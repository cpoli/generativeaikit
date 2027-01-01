"""Turning the Shakespeare corpus into letters, words and integer ids."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import IntArray, Vocabulary

__all__ = ["LETTERS", "UNK", "build_vocabulary", "encode_letters", "letters", "words"]

LETTERS = " abcdefghijklmnopqrstuvwxyz"
"""str: Shannon's 27-symbol alphabet, the space first."""

UNK = "<unk>"
"""str: The token every out-of-vocabulary word maps to; it always has id 0."""

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*|[.,;:!?]")
_NOT_LETTER = re.compile(r"[^a-z]+")


def letters(text: str) -> str:
    """Reduce text to Shannon's alphabet: lower-case ``a``-``z`` and single spaces.

    Every run of characters that are not letters becomes one space, as in
    Shannon's 1948 and 1951 experiments.

    Parameters
    ----------
    text
        Any text.

    Returns
    -------
    str
        The reduced text, 27 symbols at most.

    Examples
    --------
    >>> letters("To be, or not to be: that is the question.")
    'to be or not to be that is the question'
    """
    return _NOT_LETTER.sub(" ", text.lower()).strip()


def encode_letters(text: str) -> IntArray:
    """Map a string over :data:`LETTERS` to ids 0-26 (the space is 0).

    Parameters
    ----------
    text
        A string over :data:`LETTERS`, as from :func:`letters`.

    Returns
    -------
    numpy.ndarray
        One id per character.

    Raises
    ------
    ValueError
        ``text`` has a character outside :data:`LETTERS`; pass it through
        :func:`letters` first.

    Examples
    --------
    >>> encode_letters("ab c").tolist()
    [1, 2, 0, 3]
    """
    codes = np.frombuffer(text.encode("ascii", errors="replace"), dtype=np.uint8)
    ids = np.where(codes == ord(" "), 0, codes.astype(np.int64) - ord("a") + 1)
    if ((ids < 0) | (ids > 26)).any():
        raise ValueError("text must contain only 'a'-'z' and spaces; call letters() first")
    out: IntArray = ids
    return out


def words(text: str) -> list[str]:
    """Split text into lower-case words and punctuation marks.

    Curly apostrophes are straightened, so ``"Caesar’s"`` is one word.

    Parameters
    ----------
    text
        Any text.

    Returns
    -------
    list of str
        The tokens in reading order.

    Examples
    --------
    >>> words("Friends, Romans, countrymen, lend me your ears;")
    ['friends', ',', 'romans', ',', 'countrymen', ',', 'lend', 'me', 'your', 'ears', ';']
    """
    return _WORD.findall(text.lower().replace("’", "'"))


def build_vocabulary(
    tokens: Iterable[str], min_count: int = 1, max_size: int | None = None
) -> Vocabulary:
    """Build a vocabulary from the most frequent tokens, with :data:`UNK` as id 0.

    Parameters
    ----------
    tokens
        The training tokens.
    min_count
        Keep only tokens seen at least this often.
    max_size
        Keep at most this many entries, :data:`UNK` included.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.Vocabulary
        Tokens ordered by decreasing count, ties broken alphabetically.

    Examples
    --------
    >>> vocab = build_vocabulary("a b a c a b".split(), min_count=2)
    >>> vocab.tokens
    ('<unk>', 'a', 'b')
    >>> vocab.encode(["a", "c"]).tolist()
    [1, 0]
    """
    _validation.integer(min_count, "min_count", 1)
    if max_size is not None:
        _validation.integer(max_size, "max_size", 1)
    counts = Counter(tokens)
    counts.pop(UNK, None)
    kept = sorted((t for t, c in counts.items() if c >= min_count), key=lambda t: (-counts[t], t))
    if max_size is not None:
        kept = kept[: max_size - 1]
    return Vocabulary((UNK, *kept))
