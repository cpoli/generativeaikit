"""Character tokenization and seeded batching of token ids.

:class:`CharTokenizer` maps each character of a fixed vocabulary to its index,
and :func:`batches` draws random ``(x, y)`` context windows from an id array,
with ``y`` shifted one step ahead of ``x`` for next-token prediction.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = ["Batch", "CharTokenizer", "batches"]

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class CharTokenizer:
    """A character-level tokenizer over a sorted vocabulary of unique characters.

    Parameters
    ----------
    chars
        The vocabulary: distinct characters in sorted order. Character
        ``chars[i]`` has id ``i``.

    Raises
    ------
    ValueError
        ``chars`` is empty, unsorted or has repeated characters.

    References
    ----------
    Karpathy, A. (2015). *The Unreasonable Effectiveness of Recurrent Neural
    Networks*, the char-rnn setup this tokenizer follows.

    Examples
    --------
    >>> tok = CharTokenizer.from_text("to be or not to be")
    >>> tok.chars
    ' benort'
    >>> tok.decode(tok.encode("not to be"))
    'not to be'
    """

    chars: str

    def __post_init__(self) -> None:
        if not self.chars or "".join(sorted(set(self.chars))) != self.chars:
            raise ValueError("chars must be non-empty, sorted and without repeats")

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Return the tokenizer whose vocabulary is every character in ``text``."""
        return cls("".join(sorted(set(text))))

    @property
    def vocab_size(self) -> int:
        """int: Number of characters in the vocabulary."""
        return len(self.chars)

    def encode(self, text: str) -> IntArray:
        """Return the ``int64`` ids of the characters of ``text``.

        Raises
        ------
        ValueError
            ``text`` has a character outside the vocabulary.
        """
        index = {ch: i for i, ch in enumerate(self.chars)}
        try:
            return np.array([index[ch] for ch in text], dtype=np.int64)
        except KeyError as err:
            raise ValueError(f"character {err.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids: IntArray) -> str:
        """Return the text whose characters have the given ids.

        Raises
        ------
        TypeError
            ``ids`` is not an integer array.
        ValueError
            An id is outside ``[0, vocab_size)``.
        """
        _validation.array(ids, "ids", ndim=1, kind="iu")
        if ids.size and (np.min(ids) < 0 or np.max(ids) >= self.vocab_size):
            raise ValueError(f"ids must be in [0, {self.vocab_size})")
        return "".join(self.chars[i] for i in ids.tolist())


@dataclass(frozen=True)
class Batch:
    """One batch of next-token prediction windows.

    Attributes
    ----------
    x
        ``(batch, context)`` input ids.
    y
        ``(batch, context)`` targets: ``y[:, t]`` is the id after ``x[:, t]``.
    """

    x: IntArray
    y: IntArray


def batches(ids: IntArray, context: int, batch: int, seed: int) -> Iterator[Batch]:
    """Yield random next-token windows from ``ids`` forever.

    Each row is ``ids[s : s + context]`` with its target ``ids[s + 1 : s + context + 1]``,
    for a start ``s`` drawn uniformly from every valid position.

    Parameters
    ----------
    ids
        1D integer array of token ids, longer than ``context``.
    context
        Window length.
    batch
        Rows per batch.
    seed
        Seed of the iterator's generator; the same seed yields the same stream.

    Yields
    ------
    Batch
        The next batch.

    Raises
    ------
    TypeError
        ``ids`` is not an integer array.
    ValueError
        ``ids`` is not longer than ``context``, or ``context`` or ``batch`` is below 1.

    Examples
    --------
    >>> b = next(batches(np.arange(10), context=3, batch=2, seed=0))
    >>> bool((b.y - b.x == 1).all())
    True
    """
    _validation.array(ids, "ids", ndim=1, kind="iu")
    _validation.integer(context, "context", 1)
    _validation.integer(batch, "batch", 1)
    _validation.seed(seed)
    if len(ids) <= context:
        raise ValueError("ids must be longer than context")
    rng = np.random.default_rng(seed)
    offsets = np.arange(context)
    while True:
        starts = rng.integers(0, len(ids) - context, size=batch)
        rows = starts[:, None] + offsets
        yield Batch(x=ids[rows], y=ids[rows + 1])
