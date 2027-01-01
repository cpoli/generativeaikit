"""WordPiece (Schuster and Nakajima, 2012): merges chosen by likelihood, greedy longest match.

WordPiece grows its vocabulary like BPE, one merge at a time, but scores a
candidate pair by how much it raises the likelihood of the training data under
a unigram model of the units, not by its raw count. Merging ``a`` and ``b``
into ``ab`` changes the log-likelihood by roughly

.. math::

   \\Delta \\log L \\propto \\log \\frac{c(ab)}{c(a)\\,c(b)},

so a pair of rare units that always occur together beats a pair of common
units that occur together often only by chance. Encoding does not replay the
merges: it takes the longest vocabulary entry that matches at the start of the
word, then the longest continuation (``##``-prefixed) entry, and so on.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from generativeaikit import _validation
from generativeaikit.tokens.utils.text import pretokenize

__all__ = ["CONTINUATION", "UNK_PIECE", "WordPieceTokenizer", "train_wordpiece"]

CONTINUATION = "##"
"""str: Prefix of a piece that continues a word."""

UNK_PIECE = "[UNK]"
"""str: The piece a word becomes when it cannot be segmented (id 0)."""


@dataclass(frozen=True)
class WordPieceTokenizer:
    """Greedy longest-match-first WordPiece over whitespace-split chunks.

    Attributes
    ----------
    vocab : tuple of str
        ``[UNK]``, then word-initial pieces and ``##``-prefixed continuations.
    max_chars
        Longest piece in characters (without the prefix), to bound the search.
    """

    vocab: tuple[str, ...]
    max_chars: int
    _ids: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_ids", {p: i for i, p in enumerate(self.vocab)})

    @property
    def vocab_size(self) -> int:
        """Number of pieces, and so of ids, ``[UNK]`` included."""
        return len(self.vocab)

    def _word(self, word: str) -> list[int]:
        out, start = [], 0
        while start < len(word):
            prefix = CONTINUATION if start else ""
            for end in range(min(len(word), start + self.max_chars), start, -1):
                i = self._ids.get(prefix + word[start:end])
                if i is not None:
                    out.append(i)
                    start = end
                    break
            else:
                return [0]  # BERT's rule: an unsegmentable word becomes one [UNK]
        return out

    def encode(self, text: str) -> list[int]:
        """Encode each chunk by greedy longest match.

        Parameters
        ----------
        text
            The text to encode.

        Returns
        -------
        list of int
            Token ids in text order; a chunk that cannot be segmented becomes a single id 0
            (``[UNK]``).

        Examples
        --------
        >>> tok = train_wordpiece("hug hugs hugging pug pugs " * 10, 20)
        >>> tok.tokens("hugs")
        ['hugs']
        """
        return [i for chunk in pretokenize(text, "whitespace") for i in self._word(chunk)]

    def decode(self, ids: Sequence[int]) -> str:
        """Concatenate the pieces with their ``##`` prefixes removed.

        Parameters
        ----------
        ids
            Token ids, each in ``range(vocab_size)``.

        Returns
        -------
        str
            The text; id 0 is written as ``[UNK]``.
        """
        return "".join(self.vocab[i].removeprefix(CONTINUATION) for i in ids)

    def tokens(self, text: str) -> list[str]:
        """Encode ``text`` and return the piece strings.

        Parameters
        ----------
        text
            The text to encode.

        Returns
        -------
        list of str
            One string per token, ``##`` prefixes included.
        """
        return [self.vocab[i] for i in self.encode(text)]


def _join(a: str, b: str) -> str:
    return a + b.removeprefix(CONTINUATION)


def train_wordpiece(text: str, vocab_size: int) -> WordPieceTokenizer:
    """Learn a WordPiece vocabulary by likelihood-scored merges.

    Each step merges the adjacent pair maximising ``c(ab) / (c(a) c(b))``,
    with counts weighted by word frequency; ties go to the higher pair count,
    then to the alphabetically first pair.

    Parameters
    ----------
    text
        Training text.
    vocab_size
        Target size; the base alphabet (``[UNK]``, every character and every
        ``##`` character) is always kept, so the result may be larger.

    Returns
    -------
    WordPieceTokenizer
        The trained tokenizer.

    References
    ----------
    M. Schuster and K. Nakajima, "Japanese and Korean voice search",
    *ICASSP* 2012, 5149-5152. The ``##`` convention and greedy matching are
    from Wu et al., "Google's neural machine translation system" (2016) and
    BERT (Devlin et al., 2019).

    Examples
    --------
    >>> tok = train_wordpiece("unhappy unhappily happy happily " * 5, 30)
    >>> tok.decode(tok.encode("unhappily happy")) == "unhappily happy"
    True
    """
    _validation.integer(vocab_size, "vocab_size", minimum=1)
    chunks = Counter(pretokenize(text, "whitespace"))
    seqs = [[c if i == 0 else CONTINUATION + c for i, c in enumerate(w)] for w in chunks]
    freqs = list(chunks.values())
    vocab = [UNK_PIECE, *sorted({u for s in seqs for u in s})]
    units: Counter[str] = Counter()
    pairs: Counter[tuple[str, str]] = Counter()
    where: defaultdict[tuple[str, str], set[int]] = defaultdict(set)
    for i, s in enumerate(seqs):
        for u in s:
            units[u] += freqs[i]
        for p in zip(s, s[1:], strict=False):
            pairs[p] += freqs[i]
            where[p].add(i)
    while len(vocab) < vocab_size and pairs:
        a, b = max(pairs, key=lambda p: (pairs[p] / (units[p[0]] * units[p[1]]), pairs[p], p))
        new = _join(a, b)
        vocab.append(new)
        for i in where.pop((a, b)):
            s, f = seqs[i], freqs[i]
            for u in s:
                units[u] -= f
            for p in zip(s, s[1:], strict=False):
                pairs[p] -= f
            out, j = [], 0
            while j < len(s):
                if j + 1 < len(s) and s[j] == a and s[j + 1] == b:
                    out.append(new)
                    j += 2
                else:
                    out.append(s[j])
                    j += 1
            seqs[i] = out
            for u in out:
                units[u] += f
            for p in zip(out, out[1:], strict=False):
                pairs[p] += f
                where[p].add(i)
        pairs = +pairs  # drop pairs whose count fell to zero
    longest = max(len(p.removeprefix(CONTINUATION)) for p in vocab[1:])
    return WordPieceTokenizer(tuple(vocab), longest)
