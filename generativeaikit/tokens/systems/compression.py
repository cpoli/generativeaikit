"""Gage's byte pair encoding as a compression algorithm (1994).

Repeatedly replace the most frequent pair of adjacent bytes by a byte value
that does not occur in the data, and record the replacement in a table.
Decompression expands the table in reverse order. Thirty years later the same
loop, run on a corpus instead of one file, builds the vocabularies of GPT-2
and its successors.
"""

from __future__ import annotations

from collections import Counter

from generativeaikit import _validation
from generativeaikit.tokens.core.base import Compressed

__all__ = ["bpe_compress", "bpe_decompress"]


def bpe_compress(data: bytes, max_rounds: int = 256, min_count: int = 2) -> Compressed:
    """Compress ``data`` with Gage's byte pair encoding.

    Each round finds the most frequent adjacent pair (ties go to the pair seen
    first), picks the smallest byte value absent from the data, and replaces
    every non-overlapping occurrence, left to right.

    Parameters
    ----------
    data
        The input bytes.
    max_rounds
        At most this many replacements.
    min_count
        Stop when the best pair occurs fewer times than this. A pair seen
        ``n`` times saves ``n - 3`` bytes once the 3-byte table entry is
        counted, so ``min_count=4`` never grows the output.

    Returns
    -------
    generativeaikit.tokens.core.base.Compressed
        The compressed bytes and the replacement table.

    References
    ----------
    P. Gage, "A new algorithm for data compression", *The C Users Journal*
    12(2), 23-38 (February 1994).

    Examples
    --------
    >>> c = bpe_compress(b"ABABABAB")
    >>> len(c.data), bpe_decompress(c)
    (2, b'ABABABAB')
    """
    _validation.integer(max_rounds, "max_rounds")
    _validation.integer(min_count, "min_count", minimum=2)
    seq = list(data)
    table: list[tuple[int, int, int]] = []
    for _ in range(max_rounds):
        free = sorted(set(range(256)) - set(seq) - {code for code, _, _ in table})
        pairs = Counter(zip(seq, seq[1:], strict=False))
        if not free or not pairs:
            break
        (left, right), count = pairs.most_common(1)[0]
        if count < min_count:
            break
        code, out, i = free[0], [], 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == left and seq[i + 1] == right:
                out.append(code)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        seq = out
        table.append((code, left, right))
    return Compressed(bytes(seq), tuple(table), len(data))


def bpe_decompress(compressed: Compressed) -> bytes:
    """Invert :func:`bpe_compress` by expanding the table from the last entry back.

    Parameters
    ----------
    compressed
        The output of :func:`bpe_compress`.

    Returns
    -------
    bytes
        The original data.

    Examples
    --------
    >>> bpe_decompress(bpe_compress(b"to be or not to be"))
    b'to be or not to be'
    """
    seq = list(compressed.data)
    for code, left, right in reversed(compressed.table):
        out: list[int] = []
        for b in seq:
            out.extend((left, right) if b == code else (b,))
        seq = out
    return bytes(seq)
