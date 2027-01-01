"""Token-free models: ByT5's raw UTF-8 bytes (Xue et al., 2022).

ByT5 drops the learned vocabulary: the ids are the 256 byte values shifted
past three specials, so any string in any script encodes without an unknown
token and the embedding table is tiny. The price is length. A text of
:math:`n_b` UTF-8 bytes becomes :math:`n_b` tokens instead of about
:math:`n_b / c` for a subword vocabulary of compression :math:`c`, and
self-attention costs grow as the square,

.. math::

   \\frac{\\text{cost}_{\\text{bytes}}}{\\text{cost}_{\\text{subword}}} \\approx c^2,

while robustness improves: a one-character typo changes one or two byte
tokens, but can re-segment a whole word under BPE.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from generativeaikit.tokens.core.base import Tokenizer

__all__ = ["BYTE_OFFSET", "ByteTokenizer", "bytes_per_token", "changed_tokens"]

BYTE_OFFSET = 3
"""int: Byte ``b`` has id ``b + 3``; ids 0, 1, 2 are ``<pad>``, ``</s>``, ``<unk>``."""


@dataclass(frozen=True)
class ByteTokenizer:
    """ByT5's tokenizer: UTF-8 bytes plus three specials.

    Examples
    --------
    >>> tok = ByteTokenizer()
    >>> tok.encode("hé")
    [107, 198, 172]
    >>> tok.decode(tok.encode("hé"))
    'hé'
    """

    pad: int = 0
    eos: int = 1
    unk: int = 2

    @property
    def vocab_size(self) -> int:
        """Number of ids (259), the 256 byte values plus 3 specials."""
        return 256 + BYTE_OFFSET

    def encode(self, text: str) -> list[int]:
        """UTF-8 bytes of ``text``, each shifted by :data:`BYTE_OFFSET`.

        Parameters
        ----------
        text
            The text to encode.

        Returns
        -------
        list of int
            One id per UTF-8 byte, in ``range(3, 259)``; no end-of-sequence id is added.
        """
        return [b + BYTE_OFFSET for b in text.encode("utf-8")]

    def decode(self, ids: Sequence[int]) -> str:
        """Drop the special ids and decode the remaining bytes as UTF-8.

        Parameters
        ----------
        ids
            Token ids, each in ``range(vocab_size)``.

        Returns
        -------
        str
            The text; invalid UTF-8 becomes U+FFFD.
        """
        return bytes(i - BYTE_OFFSET for i in ids if i >= BYTE_OFFSET).decode(
            "utf-8", errors="replace"
        )


def bytes_per_token(tokenizer: Tokenizer, text: str) -> float:
    """Compression: UTF-8 bytes of ``text`` per token (1.0 for :class:`ByteTokenizer`).

    Parameters
    ----------
    tokenizer
        Any tokenizer.
    text
        The text to measure on.

    Returns
    -------
    float
        Average bytes per token; higher means shorter sequences. An empty text gives 0.

    Examples
    --------
    >>> bytes_per_token(ByteTokenizer(), "To be")
    1.0
    """
    return len(text.encode("utf-8")) / max(len(tokenizer.encode(text)), 1)


def changed_tokens(tokenizer: Tokenizer, text: str, edited: str) -> int:
    """Count the tokens that an edit from ``text`` to ``edited`` changes.

    A measure of how far a small edit spreads in token space: after the
    longest common prefix and suffix of the two encodings are removed, the
    longer remainder is counted.

    Parameters
    ----------
    tokenizer
        Any tokenizer.
    text
        The original text.
    edited
        The text after the edit.

    Returns
    -------
    int
        Number of tokens in the longer remainder; 0 when the encodings are equal.

    Examples
    --------
    >>> changed_tokens(ByteTokenizer(), "thou art", "thou arr")
    1
    """
    a, b = tokenizer.encode(text), tokenizer.encode(edited)
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    return max(len(a), len(b)) - p - s
