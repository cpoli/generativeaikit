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
        """Number of distinct token ids, special tokens included."""

    def encode(self, text: str) -> list[int]:
        """Map ``text`` to a list of token ids.

        Parameters
        ----------
        text
            The text to encode.

        Returns
        -------
        list of int
            One id per token, in text order.
        """

    def decode(self, ids: Sequence[int]) -> str:
        """Map token ids back to text.

        Parameters
        ----------
        ids
            Token ids, each in ``range(vocab_size)``.

        Returns
        -------
        str
            The text the ids stand for.
        """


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
        """Compressed size over original size, counting 3 bytes per table entry.

        Below 1 the data shrank; an empty input gives 0.
        """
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
        """Return the word-to-id mapping.

        Returns
        -------
        dict of str to int
            The id of each word, which is its position in ``words``.
        """
        return {w: i for i, w in enumerate(self.words)}

    def encode(self, tokens: Sequence[str]) -> IntArray:
        """Map words to ids, dropping out-of-vocabulary words.

        Parameters
        ----------
        tokens
            Words in text order.

        Returns
        -------
        numpy.ndarray
            Integer ids of the known words, in order; shorter than ``tokens`` when some are unknown.
        """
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
        """Length of each word vector, the number of columns of ``vectors``."""
        return int(self.vectors.shape[1])

    def index(self, word: str) -> int:
        """Return the row that holds the vector of ``word``.

        Parameters
        ----------
        word
            A word of ``words``.

        Returns
        -------
        int
            Its row in ``vectors``.

        Raises
        ------
        KeyError
            ``word`` is not in ``words``.
        """
        try:
            return self.words.index(word)
        except ValueError:
            raise KeyError(word) from None

    def vector(self, word: str) -> FloatArray:
        """Return the vector of ``word``.

        Parameters
        ----------
        word
            A word of ``words``.

        Returns
        -------
        numpy.ndarray
            Shape ``(dim,)``, as trained (not normalised).

        Raises
        ------
        KeyError
            ``word`` is not in ``words``.
        """
        return np.asarray(self.vectors[self.index(word)])

    def unit(self) -> FloatArray:
        """Scale every row to unit length (zero rows stay zero).

        Returns
        -------
        numpy.ndarray
            Shape ``(len(words), dim)``; the product of two rows is their cosine similarity.
        """
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        out: FloatArray = self.vectors / np.where(norms == 0, 1.0, norms)
        return out

    def similarity(self, a: str, b: str) -> float:
        """Cosine similarity of the vectors of two words.

        Parameters
        ----------
        a, b
            Words of ``words``.

        Returns
        -------
        float
            The cosine of the angle between their vectors, in ``[-1, 1]``; 0 if either
            vector is zero.

        Raises
        ------
        KeyError
            ``a`` or ``b`` is not in ``words``.
        """
        U = self.unit()
        return float(U[self.index(a)] @ U[self.index(b)])

    def nearest(self, word: str, k: int = 5) -> list[tuple[str, float]]:
        """The ``k`` words most cosine-similar to ``word``, excluding itself.

        Parameters
        ----------
        word
            The query word.
        k
            Number of neighbours, at most ``len(words) - 1``.

        Returns
        -------
        list of tuple
            ``(word, cosine similarity)`` pairs, most similar first.

        Raises
        ------
        KeyError
            ``word`` is not in ``words``.
        """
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
        """Length of every patch in bytes, shape ``(len(starts),)``; they sum to ``length``."""
        return np.diff(np.append(self.starts, self.length)).astype(np.int64)

    def split(self, data: bytes) -> list[bytes]:
        """Cut ``data`` into its patches.

        Parameters
        ----------
        data
            The bytes that were patched, ``length`` of them.

        Returns
        -------
        list of bytes
            The patches in order; joined, they give ``data`` back.
        """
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
        """Fraction of ``flagged`` that lies in the id collection ``truth``.

        Parameters
        ----------
        truth
            Ids of the tokens that really are under-trained (any iterable of integers).

        Returns
        -------
        float
            True positives over flagged tokens, in ``[0, 1]``; 0 when nothing is flagged.
        """
        if len(self.flagged) == 0:
            return 0.0
        truth_set = {int(t) for t in truth}
        return sum(int(t) in truth_set for t in self.flagged) / len(self.flagged)
