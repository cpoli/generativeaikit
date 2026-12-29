"""Frozen result dataclasses and the :class:`Tokenizer` protocol shared by
:mod:`generativeaikit.tokens`.

Every tokenizer in this subpackage (character BPE, byte-level BPE, WordPiece,
unigram-LM, SentencePiece-style and raw bytes) satisfies :class:`Tokenizer`:
``encode`` maps text to integer ids, ``decode`` maps ids back to text, and
:func:`round_trips` checks that the pair is lossless on a given text.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

__all__ = [
    "BigramLM",
    "Compressed",
    "Embeddings",
    "GlitchReport",
    "Patches",
    "Tokenizer",
    "Vocab",
    "round_trips",
]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = IntArray = np.ndarray


@runtime_checkable
class Tokenizer(Protocol):
    """What every tokenizer in :mod:`generativeaikit.tokens` provides.

    Examples
    --------
    >>> from generativeaikit import tokens
    >>> isinstance(tokens.ByteTokenizer(), tokens.Tokenizer)
    True
    """

    @property
    def vocab_size(self) -> int:
        """Number of distinct ids, specials included."""

    def encode(self, text: str) -> list[int]:
        """Map ``text`` to a list of token ids."""

    def decode(self, ids: Sequence[int]) -> str:
        """Map token ids back to text."""


def round_trips(tokenizer: Tokenizer, text: str) -> bool:
    """Return whether ``tokenizer.decode(tokenizer.encode(text)) == text``.

    Every id must also lie in ``range(tokenizer.vocab_size)``.

    Parameters
    ----------
    tokenizer
        Any object satisfying :class:`Tokenizer`.
    text
        The text to encode and decode.

    Returns
    -------
    bool
        ``True`` when the encoding is lossless on ``text``.

    Examples
    --------
    >>> from generativeaikit import tokens
    >>> round_trips(tokens.ByteTokenizer(), "To be, or not to be")
    True
    """
    ids = tokenizer.encode(text)
    if any(not 0 <= i < tokenizer.vocab_size for i in ids):
        return False
    return tokenizer.decode(ids) == text


@dataclass(frozen=True)
class Compressed:
    """Output of Gage's byte pair compression.

    Returned by :func:`~generativeaikit.tokens.systems.compression.bpe_compress`.

    Attributes
    ----------
    data
        The compressed bytes.
    table : tuple of tuple of int
        The replacements in the order they were made: ``(code, left, right)``
        means byte ``code`` stands for the pair ``left, right``.
    original_length
        Length of the input in bytes.
    """

    data: bytes
    table: tuple[tuple[int, int, int], ...]
    original_length: int

    @property
    def ratio(self) -> float:
        """Compressed size over original size, table included (3 bytes per entry)."""
        return (len(self.data) + 3 * len(self.table)) / max(self.original_length, 1)


@dataclass(frozen=True)
class Vocab:
    """A word vocabulary sorted by decreasing count.

    Attributes
    ----------
    words : tuple of str
        The kept words, most frequent first.
    counts
        Their counts in the training tokens.
    """

    words: tuple[str, ...]
    counts: IntArray

    def __len__(self) -> int:
        return len(self.words)

    def index(self) -> dict[str, int]:
        """Return the word-to-id mapping."""
        return {w: i for i, w in enumerate(self.words)}

    def encode(self, tokens: Sequence[str]) -> IntArray:
        """Map words to ids, dropping out-of-vocabulary words."""
        lookup = self.index()
        return np.array([lookup[t] for t in tokens if t in lookup], dtype=np.int64)


@dataclass(frozen=True)
class Embeddings:
    """Word vectors with their words, plus the training-loss history if any.

    Attributes
    ----------
    words : tuple of str
        One word per row of ``vectors``.
    vectors
        Array of shape ``(len(words), dim)``.
    losses
        Training loss per epoch (empty for closed-form methods such as SVD).
    """

    words: tuple[str, ...]
    vectors: FloatArray
    losses: FloatArray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2 or self.vectors.shape[0] != len(self.words):
            raise ValueError("vectors must have one row per word")

    @property
    def dim(self) -> int:
        """Vector dimension."""
        return int(self.vectors.shape[1])

    def index(self, word: str) -> int:
        """Row of ``word``; raises ``KeyError`` for an unknown word."""
        try:
            return self.words.index(word)
        except ValueError:
            raise KeyError(word) from None

    def vector(self, word: str) -> FloatArray:
        """The vector of ``word``."""
        return np.asarray(self.vectors[self.index(word)])

    def unit(self) -> FloatArray:
        """Rows scaled to unit length (zero rows stay zero)."""
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        out: FloatArray = self.vectors / np.where(norms == 0, 1.0, norms)
        return out

    def similarity(self, a: str, b: str) -> float:
        """Cosine similarity of two words."""
        U = self.unit()
        return float(U[self.index(a)] @ U[self.index(b)])

    def nearest(self, word: str, k: int = 5) -> list[tuple[str, float]]:
        """The ``k`` words most cosine-similar to ``word``, excluding itself."""
        U = self.unit()
        i = self.index(word)
        scores = U @ U[i]
        scores[i] = -np.inf
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.words[j], float(scores[j])) for j in order]


@dataclass(frozen=True)
class Patches:
    """Byte patches cut where next-byte entropy is high (Byte Latent Transformer).

    Attributes
    ----------
    starts
        Start offset of every patch, beginning with 0.
    entropies
        Next-byte entropy in bits at every position of the input.
    length
        Number of bytes patched.
    """

    starts: IntArray
    entropies: FloatArray
    length: int

    @property
    def sizes(self) -> IntArray:
        """Length of every patch."""
        return np.diff(np.append(self.starts, self.length)).astype(np.int64)

    def split(self, data: bytes) -> list[bytes]:
        """Cut ``data`` (the patched input) into its patches."""
        ends = np.append(self.starts, self.length)[1:].tolist()
        return [data[s:e] for s, e in zip(self.starts.tolist(), ends, strict=True)]


@dataclass(frozen=True)
class BigramLM:
    """The bigram model ``softmax(embed[x] @ unembed.T)`` of glitch-token experiments.

    Attributes
    ----------
    embed
        Input embeddings, shape ``(vocab_size, dim)``.
    unembed
        Output embeddings, shape ``(vocab_size, dim)``.
    losses
        Training loss (weight decay excluded) at every step.
    """

    embed: FloatArray
    unembed: FloatArray
    losses: FloatArray


@dataclass(frozen=True)
class GlitchReport:
    """Under-trained token indicators for a toy model.

    Returned by :func:`~generativeaikit.tokens.systems.glitch.glitch_report`.

    Attributes
    ----------
    train_counts
        How often each token id occurs in the model's training data.
    embedding_norms
        Norm of each input-embedding row after training.
    unembedding_score
        Cosine similarity of each (mean-removed) unembedding row to the
        direction shared by the reference unused tokens.
    flagged
        Token ids flagged as under-trained, most suspicious first.
    """

    train_counts: IntArray
    embedding_norms: FloatArray
    unembedding_score: FloatArray
    flagged: IntArray

    def precision(self, truth: Any) -> float:
        """Fraction of ``flagged`` that lies in the id collection ``truth``."""
        if len(self.flagged) == 0:
            return 0.0
        truth_set = {int(t) for t in truth}
        return sum(int(t) in truth_set for t in self.flagged) / len(self.flagged)
