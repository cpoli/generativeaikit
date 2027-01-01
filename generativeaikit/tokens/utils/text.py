"""Pre-tokenizers and word splitting shared by the tokenizers and embeddings.

Three lossless pre-tokenizers cut text into the chunks that subword merges may
not cross; concatenating the chunks always gives the text back.
"""

from __future__ import annotations

import re

__all__ = [
    "BYTELEVEL_PATTERN",
    "META",
    "PRETOKENIZERS",
    "pretokenize",
    "split_bytelevel",
    "split_meta",
    "split_whitespace",
    "word_tokens",
]

META = "▁"
"""str: SentencePiece's visible space, U+2581 (LOWER ONE EIGHTH BLOCK)."""

BYTELEVEL_PATTERN = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"
)
"""re.Pattern: GPT-2's pre-tokenization rule, with ``\\p{L}``/``\\p{N}`` spelled for :mod:`re`."""

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_WHITESPACE = re.compile(r"\s|\S+")
_META_CHUNK = re.compile(META + r"?[^\s" + META + r"]+|" + META + r"|\s")


def split_whitespace(text: str) -> list[str]:
    """Split into words and single whitespace characters.

    Each whitespace character is its own chunk, so the split is lossless.

    Parameters
    ----------
    text
        The text to split.

    Returns
    -------
    list of str
        The chunks in order.

    Examples
    --------
    >>> split_whitespace("To be,  or")
    ['To', ' ', 'be,', ' ', ' ', 'or']
    """
    return _WHITESPACE.findall(text)


def split_meta(text: str) -> list[str]:
    """SentencePiece-style split: spaces become :data:`META` and start each chunk.

    No language-specific rule is used: the text is one stream of characters in
    which ``" "`` is replaced by ``"▁"`` (Kudo and Richardson, 2018). Other
    whitespace (newlines, tabs) is kept as one-character chunks, where
    SentencePiece would treat each line as a separate sentence.

    Parameters
    ----------
    text
        The text to split.

    Returns
    -------
    list of str
        The chunks in order; joined, they give ``text`` with its spaces replaced by
        :data:`META`.

    Examples
    --------
    >>> split_meta("To be or\\nnot")
    ['To', '▁be', '▁or', '\\n', 'not']
    """
    return _META_CHUNK.findall(text.replace(" ", META))


def split_bytelevel(text: str) -> list[str]:
    """GPT-2's regex pre-tokenization: words keep their leading space.

    Parameters
    ----------
    text
        The text to split.

    Returns
    -------
    list of str
        The chunks in order; joined, they give ``text`` back.

    Examples
    --------
    >>> split_bytelevel("I'll go, 2 men.")
    ['I', "'ll", ' go', ',', ' 2', ' men', '.']
    """
    return BYTELEVEL_PATTERN.findall(text)


PRETOKENIZERS = {"whitespace": split_whitespace, "meta": split_meta, "bytelevel": split_bytelevel}
"""dict: Pre-tokenizer functions by name."""


def pretokenize(text: str, mode: str) -> list[str]:
    """Apply the pre-tokenizer named ``mode`` (a key of :data:`PRETOKENIZERS`).

    Parameters
    ----------
    text
        The text to split.
    mode
        ``"whitespace"`` (:func:`split_whitespace`), ``"meta"`` (:func:`split_meta`) or
        ``"bytelevel"`` (:func:`split_bytelevel`).

    Returns
    -------
    list of str
        The chunks in order.

    Raises
    ------
    ValueError
        ``mode`` is unknown.
    """
    if mode not in PRETOKENIZERS:
        raise ValueError(f"unknown pre-tokenizer {mode!r}; choose from {sorted(PRETOKENIZERS)}")
    return PRETOKENIZERS[mode](text)


def word_tokens(text: str) -> list[str]:
    """Lower-case words (letters with an optional inner apostrophe) for embeddings.

    Parameters
    ----------
    text
        The text to split.

    Returns
    -------
    list of str
        The words in order; digits, punctuation and letters outside ``a-z`` are dropped.

    Examples
    --------
    >>> word_tokens("O Romeo, Romeo! wherefore art thou Romeo? 'Tis")
    ['o', 'romeo', 'romeo', 'wherefore', 'art', 'thou', 'romeo', 'tis']
    """
    return _WORD.findall(text.lower())
