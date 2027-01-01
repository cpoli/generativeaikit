"""Unigram-LM tokenization and subword regularization (Kudo, 2018).

A unigram language model gives every piece :math:`x` a probability
:math:`p(x)` and scores a segmentation :math:`\\mathbf{x} = (x_1, \\dots, x_m)`
of a word by :math:`P(\\mathbf{x}) = \\prod_i p(x_i)`. The best segmentation is
found by Viterbi over the lattice of all pieces that match the word. Training
alternates EM (the expected count of each piece over all segmentations, from
forward-backward) with pruning the pieces whose removal costs the least
likelihood, until the vocabulary has the target size. *Subword
regularization* samples a segmentation with probability proportional to
:math:`P(\\mathbf{x})^{\\alpha}` instead of always taking the best one.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.tokens.utils.text import META, pretokenize

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = np.ndarray


__all__ = ["UNK", "UnigramTokenizer", "train_unigram"]

UNK = "<unk>"
"""str: Piece 0, used for characters no piece covers."""

_UNK_PENALTY = 10.0


def _logsumexp(x: list[float]) -> float:
    m = max(x)
    if m == -math.inf:
        return m
    return m + math.log(sum(math.exp(v - m) for v in x))


@dataclass(frozen=True)
class UnigramTokenizer:
    """A unigram language model over pieces.

    Attributes
    ----------
    pieces : tuple of str
        ``<unk>`` then the pieces.
    log_probs
        Natural-log probability of each piece (``<unk>`` gets a penalty).
    pretokenizer
        ``"whitespace"`` or ``"meta"`` (SentencePiece-style).
    """

    pieces: tuple[str, ...]
    log_probs: FloatArray
    pretokenizer: str = "whitespace"
    _ids: dict[str, int] = field(init=False, repr=False, compare=False)
    _max_len: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validation.array(self.log_probs, "log_probs", shape=(len(self.pieces),), kind="f")
        object.__setattr__(self, "_ids", {p: i for i, p in enumerate(self.pieces) if i})
        object.__setattr__(self, "_max_len", max(len(p) for p in self.pieces[1:]))

    @property
    def vocab_size(self) -> int:
        """Number of pieces, and so of ids, ``<unk>`` included."""
        return len(self.pieces)

    def _edges(self, word: str) -> list[list[tuple[int, int]]]:
        """``edges[e]`` lists ``(start, id)`` of every piece ending at ``e``."""
        edges: list[list[tuple[int, int]]] = [[] for _ in range(len(word) + 1)]
        for e in range(1, len(word) + 1):
            for s in range(max(0, e - self._max_len), e):
                i = self._ids.get(word[s:e])
                if i is not None:
                    edges[e].append((s, i))
            if not any(s == e - 1 for s, _ in edges[e]):
                edges[e].append((e - 1, 0))  # an uncovered character becomes <unk>
        return edges

    def _score(self, i: int) -> float:
        return float(self.log_probs[i])

    def segment(self, word: str) -> list[int]:
        """Viterbi: the most probable segmentation of one chunk, as ids.

        Parameters
        ----------
        word
            One pre-tokenized chunk.

        Returns
        -------
        list of int
            Ids of the pieces in order; a character no piece covers becomes id 0 (``<unk>``).

        Examples
        --------
        >>> tok = UnigramTokenizer(("<unk>", "a", "b", "ab"), np.log([1e-9, 0.3, 0.3, 0.4]))
        >>> [tok.pieces[i] for i in tok.segment("abab")]
        ['ab', 'ab']
        """
        return self._viterbi(word, banned=-1)

    def _viterbi(self, word: str, banned: int) -> list[int]:
        edges = self._edges(word)
        best = np.full(len(word) + 1, -np.inf)
        best[0] = 0.0
        back: list[tuple[int, int]] = [(0, 0)] * (len(word) + 1)
        for e in range(1, len(word) + 1):
            for s, i in edges[e]:
                score = best[s] + self._score(i)
                if i != banned and score > best[e]:
                    best[e], back[e] = score, (s, i)
        out, e = [], len(word)
        while e > 0:
            s, i = back[e]
            out.append(i)
            e = s
        return out[::-1]

    def log_marginal(self, word: str, alpha: float = 1.0) -> float:
        """``log sum_x P(x)^alpha`` over all segmentations ``x`` (forward algorithm).

        Parameters
        ----------
        word
            One pre-tokenized chunk.
        alpha
            Exponent on the segmentation probabilities; 1 gives the likelihood of ``word``.

        Returns
        -------
        float
            The natural log of the sum.
        """
        return float(self._forward(self._edges(word), alpha)[-1])

    def _forward(self, edges: list[list[tuple[int, int]]], alpha: float) -> FloatArray:
        f = np.full(len(edges), -np.inf)
        f[0] = 0.0
        for e in range(1, len(edges)):
            f[e] = _logsumexp([f[s] + alpha * self._score(i) for s, i in edges[e]])
        return f

    def _expected_counts(self, word: str) -> tuple[dict[int, float], float]:
        """Posterior expected count of every piece in ``word``, and its log marginal."""
        edges = self._edges(word)
        f = self._forward(edges, 1.0)
        n = len(word)
        starts: list[list[tuple[int, int]]] = [[] for _ in range(n + 1)]
        for e in range(1, n + 1):
            for s, i in edges[e]:
                starts[s].append((e, i))
        b = np.full(n + 1, -np.inf)
        b[n] = 0.0
        for s in range(n - 1, -1, -1):
            b[s] = _logsumexp([self._score(i) + b[e] for e, i in starts[s]])
        counts: dict[int, float] = {}
        for e in range(1, n + 1):
            for s, i in edges[e]:
                post = float(np.exp(f[s] + self._score(i) + b[e] - f[n]))
                counts[i] = counts.get(i, 0.0) + post
        return counts, float(f[n])

    def sample(self, word: str, alpha: float, rng: np.random.Generator) -> list[int]:
        """Sample a segmentation with probability proportional to ``P(x)^alpha``.

        Forward-filtering, backward-sampling over the lattice; ``alpha -> inf``
        tends to Viterbi and ``alpha = 0`` is uniform over segmentations.

        Parameters
        ----------
        word
            One pre-tokenized chunk.
        alpha
            Exponent on the segmentation probabilities; larger values stay closer to Viterbi.
        rng
            Generator that draws the segmentation.

        Returns
        -------
        list of int
            Ids of the sampled pieces in order.

        Examples
        --------
        >>> tok = UnigramTokenizer(("<unk>", "a", "b", "ab"), np.log([1e-9, 0.3, 0.3, 0.4]))
        >>> len(tok.sample("ab", 1.0, np.random.default_rng(0))) in (1, 2)
        True
        """
        _validation.array(np.array(alpha, dtype=float), "alpha")
        edges = self._edges(word)
        f = self._forward(edges, alpha)
        out, e = [], len(word)
        while e > 0:
            w = [f[s] + alpha * self._score(i) for s, i in edges[e]]
            z = _logsumexp(w)
            k = int(rng.choice(len(w), p=np.exp(np.array(w) - z)))
            s, i = edges[e][k]
            out.append(i)
            e = s
        return out[::-1]

    def encode(
        self, text: str, alpha: float | None = None, rng: np.random.Generator | None = None
    ) -> list[int]:
        """Viterbi-encode ``text``, or sample each chunk when ``alpha`` is given.

        Parameters
        ----------
        text
            The text to encode.
        alpha
            Sampling exponent, as in :meth:`sample`; ``None`` takes the most probable segmentation.
        rng
            Generator for sampling; required when ``alpha`` is given.

        Returns
        -------
        list of int
            Token ids in text order; a character no piece covers becomes id 0 (``<unk>``).

        Raises
        ------
        ValueError
            ``alpha`` is given without ``rng``.
        """
        if alpha is not None and rng is None:
            raise ValueError("sampling needs an explicit rng=np.random.default_rng(seed)")
        out: list[int] = []
        for chunk in pretokenize(text, self.pretokenizer):
            if alpha is None:
                out.extend(self.segment(chunk))
            else:
                assert rng is not None
                out.extend(self.sample(chunk, alpha, rng))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        """Concatenate the pieces and turn the meta space back into spaces.

        Parameters
        ----------
        ids
            Token ids, each in ``range(vocab_size)``.

        Returns
        -------
        str
            The text; id 0 is written as ``<unk>``.
        """
        text = "".join(self.pieces[i] for i in ids)
        return text.replace(META, " ") if self.pretokenizer == "meta" else text

    def tokens(self, text: str) -> list[str]:
        """Encode ``text`` by Viterbi and return the piece strings.

        Parameters
        ----------
        text
            The text to encode.

        Returns
        -------
        list of str
            One string per token.
        """
        return [self.pieces[i] for i in self.encode(text)]


def _seed_pieces(words: Counter[str], max_len: int, seed_size: int) -> dict[str, float]:
    counts: Counter[str] = Counter()
    chars: set[str] = set()
    for w, n in words.items():
        chars.update(w)
        for s in range(len(w)):
            for e in range(s + 2, min(len(w), s + max_len) + 1):
                counts[w[s:e]] += n
    seed = {p: float(c) for p, c in counts.most_common(seed_size)}
    for w, n in words.items():
        for c in w:
            seed[c] = seed.get(c, 0.0) + n
    return seed


def _model(scores: dict[str, float], pretokenizer: str) -> UnigramTokenizer:
    pieces = sorted(scores, key=lambda p: (-scores[p], p))
    total = sum(scores.values())
    lp = np.log(np.array([scores[p] for p in pieces]) / total)
    lp = np.concatenate([[lp.min() - _UNK_PENALTY], lp])
    return UnigramTokenizer((UNK, *pieces), lp, pretokenizer)


def train_unigram(
    text: str,
    vocab_size: int,
    pretokenizer: str = "whitespace",
    max_len: int = 8,
    shrink: float = 0.75,
    em_steps: int = 2,
) -> UnigramTokenizer:
    """Train a unigram-LM tokenizer by EM and likelihood-based pruning (Kudo, 2018).

    1. Seed with the most frequent substrings (10 times ``vocab_size``) plus
       every character.
    2. Run ``em_steps`` EM steps: the new :math:`p(x)` is the expected count
       of :math:`x` over all segmentations, normalised.
    3. Score each multi-character piece by the loss of removing it: its
       Viterbi frequency times the drop from :math:`\\log p(x)` to the log
       probability of the best segmentation of :math:`x` without it.
    4. Keep the best ``shrink`` fraction (never fewer than ``vocab_size``,
       never dropping a single character) and repeat until the size is reached.

    Parameters
    ----------
    text
        Training text.
    vocab_size
        Target number of pieces (``<unk>`` excluded); single characters are
        always kept, so the result may be larger.
    pretokenizer
        ``"whitespace"`` or ``"meta"``.
    max_len
        Longest seed piece, in characters.
    shrink
        Fraction of pieces kept per pruning round, in ``(0, 1)``.
    em_steps
        EM steps per round.

    Returns
    -------
    generativeaikit.tokens.systems.unigram.UnigramTokenizer
        The trained tokenizer.

    References
    ----------
    T. Kudo, "Subword regularization: improving neural network translation
    models with multiple subword candidates", *ACL* 2018, 66-75.

    Examples
    --------
    >>> tok = train_unigram("the then there these those " * 20, 12)
    >>> tok.decode(tok.encode("there these")) == "there these"
    True
    """
    _validation.integer(vocab_size, "vocab_size", minimum=1)
    _validation.integer(max_len, "max_len", minimum=1)
    _validation.integer(em_steps, "em_steps", minimum=1)
    _validation.probability(shrink, "shrink")
    if not 0 < shrink < 1:
        raise ValueError("shrink must be in (0, 1)")
    words = Counter(pretokenize(text, pretokenizer))
    scores = _seed_pieces(words, max_len, 10 * vocab_size)
    while True:
        for _ in range(em_steps):
            model = _model(scores, pretokenizer)
            expected: dict[str, float] = dict.fromkeys(scores, 0.0)
            for w, n in words.items():
                counts, _ = model._expected_counts(w)
                for i, c in counts.items():
                    expected[model.pieces[i]] += n * c
            scores = {p: c for p, c in expected.items() if c > 0 or len(p) == 1}
            scores = {p: max(c, 1e-3) for p, c in scores.items()}  # characters stay alive
        if len(scores) <= vocab_size:
            break
        model = _model(scores, pretokenizer)
        viterbi: Counter[int] = Counter()
        for w, n in words.items():
            for i in model.segment(w):
                viterbi[i] += n
        loss: dict[str, float] = {}
        for i, p in enumerate(model.pieces[1:], start=1):
            if len(p) == 1:
                continue
            alt = sum(model._score(j) for j in model._viterbi(p, banned=i))
            loss[p] = viterbi[i] * (model._score(i) - alt)
        n_chars = sum(len(p) == 1 for p in scores)
        keep = max(vocab_size, int(len(scores) * shrink)) - n_chars
        kept = sorted(loss, key=lambda p: (-loss[p], p))[: max(keep, 0)]
        scores = {p: c for p, c in scores.items() if len(p) == 1 or p in set(kept)}
    return _model(scores, pretokenizer)
