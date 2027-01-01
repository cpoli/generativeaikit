"""Character codes for the addition world of :mod:`generativeaikit.alignment`.

Every model in the domain reads and writes ``generativeaikit.datasets.ARITHMETIC_CHARS``;
``"."`` ends an answer and pads every row after it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit.datasets import ARITHMETIC_CHARS

__all__ = ["CHARS", "STOP", "VOCAB", "decode", "encode", "response_text"]

CHARS = ARITHMETIC_CHARS
"""str: The vocabulary; character ``i`` has id ``i``."""

VOCAB = len(CHARS)
"""int: The vocabulary size, 17."""

STOP = CHARS.index(".")
"""int: Id of ``"."``, the end-of-answer and padding token."""

_IDS = {ch: i for i, ch in enumerate(CHARS)}


def encode(texts: Sequence[str], width: int | None = None) -> np.ndarray:
    """Ids ``(n, width)`` of ``texts``, right-padded with :data:`STOP`.

    Parameters
    ----------
    texts
        Strings over :data:`CHARS`.
    width
        Row length; the longest text if ``None``.

    Returns
    -------
    numpy.ndarray
        ``(n, width)`` integer ids.

    Raises
    ------
    ValueError
        A character outside :data:`CHARS`, or a text longer than ``width``.

    Examples
    --------
    >>> encode(["1+2=", "3."]).tolist()
    [[1, 10, 2, 12], [3, 16, 16, 16]]
    """
    longest = max((len(t) for t in texts), default=0)
    width = longest if width is None else width
    if longest > width:
        raise ValueError(f"a text of length {longest} does not fit in width {width}")
    out = np.full((len(texts), width), STOP, dtype=np.int64)
    for i, text in enumerate(texts):
        try:
            out[i, : len(text)] = [_IDS[ch] for ch in text]
        except KeyError as err:
            raise ValueError(f"character {err.args[0]!r} is not in the vocabulary") from None
    return out


def decode(ids: Sequence[int] | np.ndarray) -> str:
    """The text of one row of ids.

    Parameters
    ----------
    ids
        Token ids, each in ``range(VOCAB)``.

    Returns
    -------
    str
        One character per id, padding included.

    Examples
    --------
    >>> decode([1, 10, 2, 12])
    '1+2='
    """
    return "".join(CHARS[int(i)] for i in ids)


def response_text(ids: Sequence[int] | np.ndarray) -> str:
    """The text of a response up to and including its first ``"."``.

    Parameters
    ----------
    ids
        Token ids of the response, without the prompt.

    Returns
    -------
    str
        The text; everything if there is no ``"."``.

    Examples
    --------
    >>> response_text([4, 2, 16, 16, 3])
    '42.'
    """
    text = decode(ids)
    end = text.find(".")
    return text if end < 0 else text[: end + 1]
