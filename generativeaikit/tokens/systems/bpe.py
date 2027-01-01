"""Subword BPE: Sennrich et al. (2016), GPT-2 byte level (2019) and BPE-dropout (2020).

All three share one learner and one encoder. The learner counts adjacent
symbol pairs over the distinct words of a corpus, weighted by word frequency,
and repeatedly merges the most frequent pair into a new symbol. Only the words
containing the merged pair are recounted, and a heap with lazy deletion finds
the next best pair, so learning a thousand merges on Shakespeare takes seconds.
The encoder applies the learned merges to a new word in the order they were
learned (lowest rank first). BPE-dropout skips each candidate merge with
probability ``p`` at every step, so one word gets many segmentations.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import numpy as np

from generativeaikit import _validation
from generativeaikit.tokens.utils.text import META, pretokenize

__all__ = ["UNK", "BPETokenizer", "ByteBPETokenizer", "train_bpe", "train_byte_bpe"]

UNK = "<unk>"
"""str: The unknown-symbol entry, id 0 of every character-level vocabulary."""

S = TypeVar("S", bound=Hashable)
Pair = tuple[int, int]


def _learn_merges(words: dict[tuple[int, ...], int], num_merges: int, next_id: int) -> list[Pair]:
    """Learn up to ``num_merges`` merges over id sequences weighted by frequency.

    Merge ``r`` creates id ``next_id + r``. Ties in pair count go to the
    smallest pair of ids, so the result does not depend on dict order.
    """
    seqs = [list(w) for w in words]
    freqs = list(words.values())
    stats: Counter[Pair] = Counter()
    where: defaultdict[Pair, set[int]] = defaultdict(set)
    for i, s in enumerate(seqs):
        for p in zip(s, s[1:], strict=False):
            stats[p] += freqs[i]
            where[p].add(i)
    heap = [(-c, p) for p, c in stats.items()]
    heapq.heapify(heap)
    merges: list[Pair] = []
    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        if stats.get(pair, 0) != -neg:
            continue  # stale entry: the count changed since it was pushed
        new = next_id + len(merges)
        merges.append(pair)
        touched: set[Pair] = set()
        for i in where.pop(pair):
            s, f = seqs[i], freqs[i]
            for p in zip(s, s[1:], strict=False):
                stats[p] -= f
                touched.add(p)
            seqs[i] = s = _merge_all(s, pair, new)
            for p in zip(s, s[1:], strict=False):
                stats[p] += f
                where[p].add(i)
                touched.add(p)
        for p in touched:
            if stats[p] > 0:
                heapq.heappush(heap, (-stats[p], p))
            else:
                del stats[p]
    return merges


def _merge_all(s: list[int], pair: Pair, new: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair``, left to right."""
    out, i = [], 0
    while i < len(s):
        if i + 1 < len(s) and s[i] == pair[0] and s[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(s[i])
            i += 1
    return out


def _apply_merges(
    s: list[int],
    ranks: dict[Pair, int],
    next_id: int,
    dropout: float,
    rng: np.random.Generator | None,
) -> list[int]:
    """Merge ``s`` by rank; with dropout, each candidate is skipped with that probability."""
    while len(s) > 1:
        cands = [(ranks[p], i) for i, p in enumerate(zip(s, s[1:], strict=False)) if p in ranks]
        if dropout > 0 and cands:
            assert rng is not None
            keep = rng.random(len(cands)) >= dropout
            cands = [c for c, k in zip(cands, keep, strict=True) if k]
        if not cands:
            break
        best = min(r for r, _ in cands)
        positions = {i for r, i in cands if r == best}
        out, i = [], 0
        while i < len(s):
            if i in positions:
                out.append(next_id + best)
                i += 2
            else:
                out.append(s[i])
                i += 1
        s = out
    return s


def _check_dropout(dropout: float, rng: np.random.Generator | None) -> None:
    _validation.probability(dropout, "dropout")
    if dropout > 0 and rng is None:
        raise ValueError("dropout > 0 needs an explicit rng=np.random.default_rng(seed)")


@dataclass(frozen=True)
class BPETokenizer:
    """Character-level BPE with an end-of-word marker (Sennrich, Haddow and Birch, 2016).

    Ids ``0 .. n_base - 1`` are the base symbols (``<unk>``, then single
    characters, with and without the end-of-word marker); id ``n_base + r`` is
    merge ``r``. Whitespace characters are their own chunks, so decoding is
    lossless for any text whose characters were seen in training.

    Attributes
    ----------
    vocab : tuple of str
        The string of every id; merged symbols keep the marker if they end a word.
    merges : tuple of tuple of int
        Pairs of ids, in the order learned.
    n_base
        Number of base symbols.
    pretokenizer
        ``"whitespace"`` or ``"meta"`` (see :func:`~generativeaikit.tokens.utils.text.pretokenize`).
    end_of_word
        Marker appended to the last character of each chunk (``""`` for none).
    """

    vocab: tuple[str, ...]
    merges: tuple[Pair, ...]
    n_base: int
    pretokenizer: str = "whitespace"
    end_of_word: str = "</w>"
    _ranks: dict[Pair, int] = field(init=False, repr=False, compare=False)
    _ids: dict[str, int] = field(init=False, repr=False, compare=False)
    _cache: dict[str, list[int]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_ranks", {p: r for r, p in enumerate(self.merges)})
        object.__setattr__(self, "_ids", {s: i for i, s in enumerate(self.vocab[: self.n_base])})
        object.__setattr__(self, "_cache", {})

    @property
    def vocab_size(self) -> int:
        """Number of ids, the base symbols plus one per merge."""
        return len(self.vocab)

    def _symbols(self, chunk: str) -> list[int]:
        # A final character never seen word-finally falls back to its plain
        # symbol: decoding drops the marker, so nothing is lost.
        out = [self._ids.get(c, 0) for c in chunk]
        out[-1] = self._ids.get(chunk[-1] + self.end_of_word, out[-1])
        return out

    def encode(
        self, text: str, dropout: float = 0.0, rng: np.random.Generator | None = None
    ) -> list[int]:
        """Encode ``text``; ``dropout > 0`` samples a segmentation (BPE-dropout).

        Parameters
        ----------
        text
            Text to encode.
        dropout
            Probability of skipping each candidate merge at every step
            (Provilkov et al., 2020). ``0`` is ordinary BPE.
        rng
            Required when ``dropout > 0``.

        Returns
        -------
        list of int
            Token ids in text order; characters never seen in training become id 0 (``<unk>``).

        Raises
        ------
        ValueError
            ``dropout`` is positive and ``rng`` is missing.

        Examples
        --------
        >>> tok = train_bpe("low lower lowest " * 20, 10)
        >>> tok.tokens("lowest")
        ['lowest</w>']
        """
        _check_dropout(dropout, rng)
        out: list[int] = []
        for chunk in pretokenize(text, self.pretokenizer):
            if dropout == 0 and chunk in self._cache:
                out.extend(self._cache[chunk])
                continue
            ids = _apply_merges(self._symbols(chunk), self._ranks, self.n_base, dropout, rng)
            if dropout == 0:
                self._cache[chunk] = ids
            out.extend(ids)
        return out

    def decode(self, ids: Sequence[int]) -> str:
        """Concatenate the symbols, drop the end-of-word marker and undo the meta space.

        Parameters
        ----------
        ids
            Token ids, each in ``range(vocab_size)``.

        Returns
        -------
        str
            The text; id 0 is written as ``<unk>``.
        """
        text = "".join(self.vocab[i] for i in ids)
        if self.end_of_word:
            text = text.replace(self.end_of_word, "")
        return text.replace(META, " ") if self.pretokenizer == "meta" else text

    def tokens(self, text: str) -> list[str]:
        """Encode ``text`` without dropout and return the symbol strings.

        Parameters
        ----------
        text
            The text to encode.

        Returns
        -------
        list of str
            One string per token, end-of-word marker included.
        """
        return [self.vocab[i] for i in self.encode(text)]


def _base_symbols(chunks: Counter[str], end_of_word: str) -> list[str]:
    base: set[str] = set()
    for chunk in chunks:
        base.update(chunk)
        base.add(chunk[-1] + end_of_word)
    return [UNK, *sorted(base)]


def train_bpe(
    text: str, num_merges: int, pretokenizer: str = "whitespace", end_of_word: str = "</w>"
) -> BPETokenizer:
    """Learn character-level BPE merges from ``text`` (Sennrich, Haddow and Birch, 2016).

    Parameters
    ----------
    text
        Training text.
    num_merges
        Number of merge operations (vocabulary size minus the base symbols);
        fewer if the corpus runs out of pairs.
    pretokenizer
        ``"whitespace"`` (words and single whitespace characters) or
        ``"meta"`` (SentencePiece-style, see
        :func:`~generativeaikit.tokens.systems.sentencepiece.train_sentencepiece`).
    end_of_word
        Word-final marker; it lets ``"er</w>"`` (a suffix) differ from ``"er"``.

    Returns
    -------
    generativeaikit.tokens.systems.bpe.BPETokenizer
        The trained tokenizer.

    References
    ----------
    R. Sennrich, B. Haddow and A. Birch, "Neural machine translation of rare
    words with subword units", *ACL* 2016, 1715-1725.

    Examples
    --------
    >>> tok = train_bpe("low lower newest widest " * 10, 8)
    >>> tok.decode(tok.encode("lowest widest")) == "lowest widest"
    True
    """
    _validation.integer(num_merges, "num_merges")
    chunks = Counter(pretokenize(text, pretokenizer))
    base = _base_symbols(chunks, end_of_word)
    ids = {s: i for i, s in enumerate(base)}
    words = {
        tuple(ids[c + (end_of_word if i == len(w) - 1 else "")] for i, c in enumerate(w)): n
        for w, n in chunks.items()
    }
    merges = _learn_merges(words, num_merges, len(base))
    vocab = list(base)
    for a, b in merges:
        vocab.append(vocab[a] + vocab[b])
    return BPETokenizer(tuple(vocab), tuple(merges), len(base), pretokenizer, end_of_word)


@dataclass(frozen=True)
class ByteBPETokenizer:
    """Byte-level BPE with GPT-2's regex pre-tokenization (Radford et al., 2019).

    The 256 byte values are ids ``0 .. 255`` and merge ``r`` is id ``256 + r``,
    so every string encodes without an unknown token and decodes exactly.

    Attributes
    ----------
    merges : tuple of tuple of int
        Pairs of ids, in the order learned.
    """

    merges: tuple[Pair, ...]
    _ranks: dict[Pair, int] = field(init=False, repr=False, compare=False)
    _bytes: list[bytes] = field(init=False, repr=False, compare=False)
    _cache: dict[str, list[int]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        table = [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            table.append(table[a] + table[b])
        object.__setattr__(self, "_ranks", {p: r for r, p in enumerate(self.merges)})
        object.__setattr__(self, "_bytes", table)
        object.__setattr__(self, "_cache", {})

    @property
    def vocab_size(self) -> int:
        """Number of ids, the 256 byte values plus one per merge."""
        return 256 + len(self.merges)

    def token_bytes(self, i: int) -> bytes:
        """Return the bytes that token ``i`` stands for.

        Parameters
        ----------
        i
            A token id in ``range(vocab_size)``.

        Returns
        -------
        bytes
            One byte for a base token, the concatenation of both parts for a merge.
        """
        return self._bytes[i]

    def encode(
        self, text: str, dropout: float = 0.0, rng: np.random.Generator | None = None
    ) -> list[int]:
        """Encode ``text``; ``dropout > 0`` samples a segmentation (BPE-dropout).

        Parameters
        ----------
        text
            The text to encode.
        dropout
            Probability of skipping each candidate merge at every step; ``0`` is ordinary BPE.
        rng
            Generator that draws the skipped merges; required when ``dropout > 0``.

        Returns
        -------
        list of int
            Token ids in text order. No text is out of vocabulary.

        Raises
        ------
        ValueError
            ``dropout`` is positive and ``rng`` is missing.

        Examples
        --------
        >>> tok = ByteBPETokenizer(())
        >>> tok.encode("hé")
        [104, 195, 169]
        """
        _check_dropout(dropout, rng)
        out: list[int] = []
        for chunk in pretokenize(text, "bytelevel"):
            if dropout == 0 and chunk in self._cache:
                out.extend(self._cache[chunk])
                continue
            ids = _apply_merges(list(chunk.encode("utf-8")), self._ranks, 256, dropout, rng)
            if dropout == 0:
                self._cache[chunk] = ids
            out.extend(ids)
        return out

    def decode(self, ids: Sequence[int]) -> str:
        """Join the bytes of the tokens and decode them as UTF-8.

        Parameters
        ----------
        ids
            Token ids, each in ``range(vocab_size)``.

        Returns
        -------
        str
            The text. Ids that cut a multi-byte character in two give U+FFFD there.
        """
        return b"".join(self._bytes[i] for i in ids).decode("utf-8", errors="replace")


def train_byte_bpe(text: str, num_merges: int) -> ByteBPETokenizer:
    """Learn byte-level BPE merges over GPT-2 pre-tokenized chunks.

    Parameters
    ----------
    text
        Training text.
    num_merges
        Number of merges; the vocabulary has ``256 + num_merges`` entries.

    Returns
    -------
    ByteBPETokenizer
        The trained tokenizer.

    References
    ----------
    A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever,
    "Language models are unsupervised multitask learners", OpenAI technical
    report (2019), section 2.2.

    Examples
    --------
    >>> tok = train_byte_bpe("the cat the hat the bat " * 5, 5)
    >>> tok.token_bytes(tok.encode(" the")[0])
    b' the'
    """
    _validation.integer(num_merges, "num_merges")
    chunks = Counter(pretokenize(text, "bytelevel"))
    words: Counter[tuple[int, ...]] = Counter()
    for w, n in chunks.items():
        words[tuple(w.encode("utf-8"))] += n
    return ByteBPETokenizer(tuple(_learn_merges(dict(words), num_merges, 256)))
