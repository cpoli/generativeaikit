"""fastText (Bojanowski et al., 2017): word vectors from character n-grams.

A word is padded as ``<word>`` and represented by itself plus its character
n-grams of length 3 to 6, each hashed into one of :math:`B` buckets. Its
vector is the mean of those rows, trained with the skip-gram
negative-sampling loss of :mod:`~generativeaikit.tokens.systems.word2vec`:

.. math::

   v_w = \\frac{1}{|G_w|} \\sum_{g \\in G_w} z_g.

Because the n-gram rows are shared, a word never seen in training (a
misspelling, an unusual inflection) still gets a vector: the mean of the
rows of its n-grams.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.tokens.core.base import Embeddings, Vocab
from generativeaikit.tokens.utils.sgns import train_sgns

__all__ = ["FastText", "char_ngrams", "fnv1a", "train_fasttext"]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = np.ndarray


def fnv1a(text: str) -> int:
    """The 32-bit FNV-1a hash of the UTF-8 bytes of ``text`` (the hash fastText uses).

    Parameters
    ----------
    text
        The string to hash.

    Returns
    -------
    int
        The hash, in ``range(2**32)``.

    Examples
    --------
    >>> fnv1a("")
    2166136261
    >>> hex(fnv1a("a"))
    '0xe40c292c'
    """
    h = 2166136261
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return h


def char_ngrams(word: str, n_min: int = 3, n_max: int = 6) -> list[str]:
    """Character n-grams of ``<word>``, shortest first; the padded word itself is excluded.

    Parameters
    ----------
    word
        The word, without the ``<`` and ``>`` padding.
    n_min, n_max
        Shortest and longest n-gram, in characters, padding included.

    Returns
    -------
    list of str
        The n-grams, with repeats if the word has them; empty if the padded word is no longer
        than ``n_min``.

    Examples
    --------
    >>> char_ngrams("where", 3, 3)
    ['<wh', 'whe', 'her', 'ere', 're>']
    """
    _validation.integer(n_min, "n_min", minimum=1)
    _validation.integer(n_max, "n_max", minimum=n_min)
    w = f"<{word}>"
    return [
        w[i : i + n] for n in range(n_min, n_max + 1) for i in range(len(w) - n + 1) if n < len(w)
    ]


@dataclass(frozen=True)
class FastText:
    """Trained fastText rows: one per vocabulary word, then one per hash bucket.

    Attributes
    ----------
    words : tuple of str
        The vocabulary.
    rows
        Input matrix of shape ``(len(words) + buckets, dim)``.
    buckets
        Number of hash buckets.
    n_min
        Shortest n-gram, in characters, padding included.
    n_max
        Longest n-gram, in characters, padding included.
    losses
        Mean loss per pair of each epoch.
    """

    words: tuple[str, ...]
    rows: FloatArray
    buckets: int
    n_min: int
    n_max: int
    losses: FloatArray

    def subword_rows(self, word: str) -> list[int]:
        """Return the rows of ``rows`` that the n-grams of ``word`` hash to.

        Parameters
        ----------
        word
            Any word, in the vocabulary or not.

        Returns
        -------
        list of int
            One row index of ``rows`` per n-gram, at least ``len(words)``; n-grams whose hashes
            collide share a row.
        """
        V = len(self.words)
        return [V + fnv1a(g) % self.buckets for g in char_ngrams(word, self.n_min, self.n_max)]

    def vector(self, word: str) -> FloatArray:
        """Vector of any word: its own row (if in the vocabulary) averaged with its n-gram rows.

        A word with neither gets the zero vector.

        Parameters
        ----------
        word
            Any word, in the vocabulary or not.

        Returns
        -------
        numpy.ndarray
            The vector, shape ``(dim,)``.
        """
        ids = self.subword_rows(word)
        if word in self.words:
            ids.append(self.words.index(word))
        if not ids:
            return np.zeros(self.rows.shape[1])
        return np.asarray(self.rows[ids].mean(axis=0))

    def embeddings(self, words: Sequence[str] | None = None) -> Embeddings:
        """Vectors of ``words`` (default: the vocabulary), out-of-vocabulary allowed.

        Parameters
        ----------
        words
            The words to embed; ``None`` means the whole vocabulary.

        Returns
        -------
        generativeaikit.tokens.core.base.Embeddings
            One row per word, built from its character n-grams.
        """
        chosen = self.words if words is None else tuple(words)
        return Embeddings(chosen, np.array([self.vector(w) for w in chosen]), self.losses)


def train_fasttext(
    tokens: Sequence[str],
    vocab: Vocab,
    dim: int = 20,
    buckets: int = 1500,
    n_min: int = 3,
    n_max: int = 6,
    window: int = 2,
    negatives: int = 5,
    epochs: int = 3,
    lr: float = 0.05,
    batch: int = 256,
    subsample: float = 1e-3,
    seed: int = DEFAULT_SEED,
) -> FastText:
    """Train skip-gram vectors whose input is the mean of word and hashed n-gram rows.

    Parameters
    ----------
    tokens
        Training words in text order; out-of-vocabulary tokens are dropped.
    vocab
        Words with their own row.
    dim
        Vector dimension.
    buckets
        Hash buckets for the n-grams (fastText uses two million).
    n_min, n_max
        N-gram lengths.
    window, negatives, epochs, lr, batch, subsample
        As in :func:`~generativeaikit.tokens.systems.word2vec.train_word2vec`.
    seed
        Seed of every random choice.

    Returns
    -------
    FastText
        The trained rows.

    References
    ----------
    P. Bojanowski, E. Grave, A. Joulin and T. Mikolov, "Enriching word
    vectors with subword information", *TACL* 5 (2017), 135-146.

    Examples
    --------
    >>> from generativeaikit.tokens import build_vocab
    >>> toks = "walk walked walking talk talked talking".split() * 20
    >>> ft = train_fasttext(toks, build_vocab(toks), dim=8, buckets=50, epochs=2)
    >>> ft.vector("talks").shape
    (8,)
    """
    _validation.integer(buckets, "buckets", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    V = len(vocab)
    probe = FastText(vocab.words, np.zeros((0, 0)), buckets, n_min, n_max, np.zeros(0))
    rows = [[w, *probe.subword_rows(word)] for w, word in enumerate(vocab.words)]
    W, losses = train_sgns(
        vocab.encode(tokens),
        rows,
        V + buckets,
        dim,
        window,
        negatives,
        epochs,
        lr,
        batch,
        subsample,
        rng,
    )
    return FastText(vocab.words, W, buckets, n_min, n_max, losses)
