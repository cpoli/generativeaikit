"""What a tokenizer costs its users: longer texts in some languages, harder sums.

The same sentence can need several times more tokens in one language than in
another, which means a higher price and a shorter usable context (Petrov et al.
2023). How digits are grouped matters too: cut from the left, *1234* becomes
``123|4`` and its groups no longer line up with those of the numbers that were
added (Singh and Strouse 2024).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.tokens.core.base import Tokenizer

__all__ = ["chunk_predictability", "group_digits", "tokenization_premium"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


def tokenization_premium(
    tokenizer: Tokenizer, texts: Mapping[str, str], reference: str
) -> dict[str, float]:
    """Tokens needed for each translation of a text, relative to a reference language.

    Parameters
    ----------
    tokenizer
        Any tokenizer with ``encode``.
    texts
        The same text in several languages, keyed by language.
    reference
        Key of the language whose token count is 1.

    Returns
    -------
    dict
        Token count of each text divided by that of the reference.

    References
    ----------
    A. Petrov, E. La Malfa, P. Torr and A. Bibi, "Language model tokenizers
    introduce unfairness between languages", *NeurIPS* 36 (2023),
    arXiv:2305.15425.

    Examples
    --------
    >>> from generativeaikit.tokens import ByteTokenizer
    >>> tokenization_premium(ByteTokenizer(), {"en": "peace", "ru": "мир"}, "en")
    {'en': 1.0, 'ru': 1.2}
    """
    if reference not in texts:
        raise ValueError(f"reference {reference!r} is not one of the texts")
    n = {name: len(tokenizer.encode(text)) for name, text in texts.items()}
    return {name: count / n[reference] for name, count in n.items()}


def group_digits(number: int, width: int = 3, direction: str = "left") -> list[str]:
    """Cut a number into tokens of at most ``width`` digits.

    Parameters
    ----------
    number
        A non-negative integer.
    width
        Digits per token.
    direction
        ``"left"`` starts cutting at the first digit, as a tokenizer reading left to right
        does; ``"right"`` starts at the units, as thousands separators do.

    Returns
    -------
    list of str
        The tokens, in reading order.

    Examples
    --------
    >>> group_digits(1234567), group_digits(1234567, direction="right")
    (['123', '456', '7'], ['1', '234', '567'])
    """
    _validation.integer(number, "number", minimum=0)
    _validation.integer(width, "width", minimum=1)
    if direction not in ("left", "right"):
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    s = str(number)
    first = len(s) % width if direction == "right" else 0
    cuts = [0, *range(first or width, len(s), width), len(s)]
    return [s[a:b] for a, b in zip(cuts, cuts[1:], strict=False)]


def chunk_predictability(digits: int = 3, width: int = 2, direction: str = "left") -> FloatArray:
    """Best accuracy at guessing each answer token of ``a + b`` from the aligned input tokens.

    The guesser knows the whole table of sums but sees only the tokens of ``a``
    and ``b`` at the same place as the answer token: counted from the front for
    ``"left"`` and from the back for ``"right"``, where a token missing in the
    inputs is treated as empty. It measures how much of a sum can be done one
    token at a time; no network is trained.

    Parameters
    ----------
    digits
        Digits of ``a`` and of ``b``; all pairs without leading zeros are counted, so at
        most 3.
    width
        Digits per token.
    direction
        Grouping direction, as in :func:`group_digits`.

    Returns
    -------
    numpy.ndarray
        Accuracy for sums with ``digits`` digits and for sums with one digit more, shape
        ``(2,)``, averaged over the answer tokens.

    References
    ----------
    A. K. Singh and DJ Strouse, "Tokenization counts: the impact of
    tokenization on arithmetic in frontier LLMs", arXiv:2402.14903 (2024).

    Examples
    --------
    >>> chunk_predictability(1, 1, "right").tolist()
    [1.0, 0.5]
    """
    _validation.integer(digits, "digits", minimum=1)
    if digits > 3:
        raise ValueError(f"digits must be at most 3, got {digits}")
    lo, hi = 10 ** (digits - 1) if digits > 1 else 0, 10**digits
    back = direction == "right"
    chunks = [group_digits(n, width, direction)[:: -1 if back else 1] for n in range(2 * hi)]
    depth = max(map(len, chunks))
    table = np.full((2 * hi, depth), -1, dtype=np.int64)
    for n, parts in enumerate(chunks):
        table[n, : len(parts)] = [int(p) + 10 ** len(p) for p in parts]
    a, b = (g.ravel() for g in np.meshgrid(np.arange(lo, hi), np.arange(lo, hi)))
    total, base = a + b, 2 * 10**width + 1
    right, count = np.zeros(2), np.zeros(2)
    longer = total >= hi
    for j in range(depth):
        seen = (table[a, j] + 1) * base + table[b, j] + 1
        answer = table[total, j] + 1
        contexts, context = np.unique(seen, return_inverse=True)
        joint = np.zeros((len(contexts), base))
        np.add.at(joint, (context, answer), 1.0)
        hit = joint.argmax(axis=1)[context] == answer
        for k in range(2):
            use = (longer == bool(k)) & (answer > 0)
            right[k] += hit[use].sum()
            count[k] += use.sum()
    out: FloatArray = right / count
    return out
