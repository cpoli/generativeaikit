"""Formal languages: Dyck-k words, a toy PCFG, and copy, reverse and sort tasks.

Dyck words test whether a model tracks nesting depth; the PCFG gives sentences
with an exact probability, so a language model's loss can be compared with the
true entropy; the copy, reverse and sort tasks are the standard algorithmic
probes for attention and position schemes.
"""

from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = [
    "PCFG",
    "DyckData",
    "PCFGSample",
    "SequenceTask",
    "dyck",
    "sequence_task",
    "toy_pcfg",
]

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_BRACKETS = ("()", "[]", "{}", "<>")


@dataclass(frozen=True)
class SequenceTask:
    """Token sequences with a mask over the positions a model must predict.

    Attributes
    ----------
    tokens
        ``(n, T)`` token ids.
    mask
        ``(n, T)`` booleans, ``True`` where ``tokens`` is a target (the answer part).
        For next-token training use inputs ``tokens[:, :-1]``, targets
        ``tokens[:, 1:]`` and loss weights ``mask[:, 1:]``.
    vocab
        The string of each token id.
    """

    tokens: IntArray
    mask: BoolArray
    vocab: tuple[str, ...]


# --- Dyck-k ------------------------------------------------------------------------------


@dataclass(frozen=True)
class DyckData:
    """Balanced bracket words.

    Attributes
    ----------
    tokens
        ``(n, length)`` ids: bracket type ``j`` opens as ``2j`` and closes as ``2j + 1``.
    depth
        ``(n, length)`` nesting depth after each token.
    vocab
        The bracket characters, ``"()"``, ``"[]"``, ... in id order.
    """

    tokens: IntArray
    depth: IntArray
    vocab: tuple[str, ...]


def _dyck_paths(length: int) -> FloatArray:
    """``P[r, d]``: number of non-negative +-1 walks of ``r`` steps from depth ``d`` to 0."""
    P = np.zeros((length + 1, length + 2))
    P[0, 0] = 1.0
    for r in range(1, length + 1):
        P[r, : length + 1] = P[r - 1, 1 : length + 2]
        P[r, 1 : length + 1] += P[r - 1, :length]
    return P


def dyck(n: int, k: int, length: int, seed: int) -> DyckData:
    """Sample ``n`` Dyck-``k`` words of a given length, uniformly at random.

    Each step opens a bracket with the probability that keeps the word uniform
    over all Dyck-1 shapes of that length (a ratio of ballot numbers); opened
    brackets take one of ``k`` types uniformly, so every Dyck-``k`` word of that
    length is equally likely.

    Parameters
    ----------
    n
        Number of words.
    k
        Number of bracket types, 1 to 4.
    length
        Word length; even and at least 2.
    seed
        Random seed.

    Returns
    -------
    DyckData
        The words, their depth profiles and the bracket vocabulary.

    Raises
    ------
    ValueError
        ``k`` is not in 1..4 or ``length`` is odd or below 2.

    References
    ----------
    Chomsky, N. and Schützenberger, M. P. (1963). The algebraic theory of
    context-free languages. Hewitt, J. et al. (2020). RNNs can generate bounded
    hierarchical languages with optimal memory. EMNLP.

    Examples
    --------
    >>> d = dyck(1, k=2, length=6, seed=0)
    >>> "".join(d.vocab[t] for t in d.tokens[0])
    '[[[]]]'
    """
    _validation.integer(n, "n", 1)
    _validation.integer(k, "k", 1)
    _validation.integer(length, "length", 2)
    _validation.seed(seed)
    if k > len(_BRACKETS):
        raise ValueError(f"k must be at most {len(_BRACKETS)}")
    if length % 2:
        raise ValueError("length must be even")
    rng = np.random.default_rng(seed)
    P = _dyck_paths(length)
    u = rng.random((n, length))
    kinds = rng.integers(0, k, size=(n, length))
    tokens = np.empty((n, length), dtype=np.int64)
    depths = np.empty((n, length), dtype=np.int64)
    stack = np.zeros((n, length // 2 + 1), dtype=np.int64)
    depth = np.zeros(n, dtype=np.int64)
    rows = np.arange(n)
    for t in range(length):
        r = length - t
        p_open = P[r - 1, depth + 1] / P[r, depth]
        opening = u[:, t] < p_open
        top = stack[rows, np.maximum(depth - 1, 0)]
        tokens[:, t] = np.where(opening, 2 * kinds[:, t], 2 * top + 1)
        stack[rows[opening], depth[opening]] = kinds[opening, t]
        depth = depth + np.where(opening, 1, -1)
        depths[:, t] = depth
    return DyckData(tokens=tokens, depth=depths, vocab=tuple("".join(_BRACKETS[:k])))


# --- PCFG --------------------------------------------------------------------------------

Rules = Mapping[str, Sequence[tuple[tuple[str, ...], float]]]


@dataclass(frozen=True)
class PCFGSample:
    """Sentences sampled from a :class:`PCFG`.

    Attributes
    ----------
    sentences
        Each sentence as a tuple of words.
    tokens
        ``(n, max_length)`` word ids, padded with 0 (``"<pad>"``).
    lengths
        ``(n,)`` sentence lengths.
    log_probs
        ``(n,)`` exact log-probability of each sentence, summed over all its parses.
    derivation_log_probs
        ``(n,)`` log-probability of the derivation that was actually sampled.
    vocab
        ``"<pad>"`` followed by the sorted terminals.
    """

    sentences: tuple[tuple[str, ...], ...]
    tokens: IntArray
    lengths: IntArray
    log_probs: FloatArray
    derivation_log_probs: FloatArray
    vocab: tuple[str, ...]


@dataclass(frozen=True)
class PCFG:
    """A probabilistic context-free grammar in Chomsky normal form.

    Parameters
    ----------
    start
        The start symbol.
    rules
        For each nonterminal, its ``(rhs, probability)`` rules. A right-hand side
        is one terminal or two nonterminals, and each nonterminal's rule
        probabilities sum to 1.

    Raises
    ------
    ValueError
        ``start`` has no rules, a rule is not in normal form, or probabilities do
        not sum to 1.

    References
    ----------
    Booth, T. L. and Thompson, R. A. (1973). Applying probability measures to
    abstract languages. Baker, J. K. (1979). Trainable grammars for speech
    recognition (the inside algorithm).
    """

    start: str
    rules: Rules

    def __post_init__(self) -> None:
        if self.start not in self.rules:
            raise ValueError(f"start symbol {self.start!r} has no rules")
        for lhs, options in self.rules.items():
            if abs(sum(p for _, p in options) - 1) > 1e-9:
                raise ValueError(f"rule probabilities of {lhs!r} must sum to 1")
            for rhs, _ in options:
                terminal = len(rhs) == 1 and rhs[0] not in self.rules
                binary = len(rhs) == 2 and all(s in self.rules for s in rhs)
                if not (terminal or binary):
                    raise ValueError(
                        f"rule {lhs} -> {rhs} must have one terminal or two nonterminals"
                    )

    @cached_property
    def _tables(self) -> tuple[dict[str, int], dict[str, FloatArray], FloatArray]:
        index = {a: i for i, a in enumerate(self.rules)}
        m = len(index)
        words: dict[str, FloatArray] = {}
        B = np.zeros((m, m, m))
        for lhs, options in self.rules.items():
            for rhs, p in options:
                if len(rhs) == 1:
                    words.setdefault(rhs[0], np.zeros(m))[index[lhs]] += p
                else:
                    B[index[lhs], index[rhs[0]], index[rhs[1]]] += p
        return index, words, B

    @property
    def terminals(self) -> tuple[str, ...]:
        """tuple of str: The sorted terminal words."""
        return tuple(sorted(self._tables[1]))

    def log_prob(self, sentence: Sequence[str]) -> float:
        """Return the exact log-probability of a sentence with the inside algorithm.

        The probability sums over every parse, so ambiguous sentences (such as a
        prepositional phrase that can attach to the verb or the noun) count each
        parse. Ungrammatical sentences have log-probability ``-inf``.
        """
        index, words, _ = self._tables
        if not sentence or any(w not in words for w in sentence):
            return -math.inf
        return float(self._inside([tuple(sentence)])[0])

    def _inside(self, batch: Sequence[tuple[str, ...]]) -> FloatArray:
        """Log inside probabilities of grammatical sentences that share one length."""
        index, words, B = self._tables
        m, N, L = len(index), len(batch), len(batch[0])
        chart = np.zeros((N, L + 1, L + 1, m))
        flat_B = B.reshape(m, -1).T  # (b * c, a)
        diag = np.arange(L)
        chart[:, diag, diag + 1] = [[words[w] for w in sent] for sent in batch]
        for span in range(2, L + 1):
            left = np.arange(L - span + 1)[:, None]
            mid = left + np.arange(1, span)  # every split point of every span at once
            pairs = chart[:, left, mid][..., :, None] * chart[:, mid, left + span][..., None, :]
            inside = pairs.sum(2).reshape(N, len(left), -1) @ flat_B
            chart[:, left[:, 0], left[:, 0] + span] = inside
        p = chart[:, 0, L, index[self.start]]
        with np.errstate(divide="ignore"):
            out: FloatArray = np.log(p)
        return out

    def sample(self, n: int, seed: int) -> PCFGSample:
        """Sample ``n`` sentences by top-down expansion from the start symbol.

        Examples
        --------
        >>> s = toy_pcfg().sample(2, seed=0)
        >>> [" ".join(x) for x in s.sentences]
        ['the cat sleeps', 'a dog sleeps']
        """
        _validation.integer(n, "n", 1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        choices = {
            lhs: (list(itertools.accumulate(p for _, p in opts)), [rhs for rhs, _ in opts])
            for lhs, opts in self.rules.items()
        }
        logs = {lhs: [math.log(p) for _, p in opts] for lhs, opts in self.rules.items()}
        draws = rng.random(4096).tolist()
        buffer, used = draws, 0
        sentences: list[tuple[str, ...]] = []
        derivation = np.zeros(n)
        for s in range(n):
            words: list[str] = []
            stack = [self.start]
            logp = 0.0
            while stack:
                sym = stack.pop()
                if sym not in choices:
                    words.append(sym)
                    continue
                if used == len(buffer):
                    buffer, used = rng.random(4096).tolist(), 0
                cum, rhss = choices[sym]
                j = min(bisect.bisect_right(cum, buffer[used]), len(rhss) - 1)
                used += 1
                logp += logs[sym][j]
                stack.extend(reversed(rhss[j]))
            sentences.append(tuple(words))
            derivation[s] = logp
        by_length: dict[int, list[tuple[str, ...]]] = {}
        for sent in set(sentences):
            by_length.setdefault(len(sent), []).append(sent)
        cache: dict[tuple[str, ...], float] = {}
        for group in by_length.values():
            cache.update(zip(group, self._inside(group).tolist(), strict=True))
        vocab = ("<pad>", *self.terminals)
        ids = {w: i for i, w in enumerate(vocab)}
        lengths = np.array([len(x) for x in sentences], dtype=np.int64)
        tokens = np.zeros((n, int(np.max(lengths))), dtype=np.int64)
        for s, sent in enumerate(sentences):
            tokens[s, : len(sent)] = [ids[w] for w in sent]
        return PCFGSample(
            sentences=tuple(sentences),
            tokens=tokens,
            lengths=lengths,
            log_probs=np.array([cache[x] for x in sentences]),
            derivation_log_probs=derivation,
            vocab=vocab,
        )


def toy_pcfg() -> PCFG:
    """Return a small English-like PCFG with prepositional-phrase ambiguity.

    ``S -> NP VP``; ``NP -> Det N | NP PP``; ``VP -> V NP | VP PP | sleeps``;
    ``PP -> P NP``, over eleven words. The recursive rules are subcritical, so
    sentences are finite with probability 1 and short on average.

    Examples
    --------
    >>> g = toy_pcfg()
    >>> round(g.log_prob("the cat sleeps".split()), 4)
    -3.1011
    """
    return PCFG(
        "S",
        {
            "S": ((("NP", "VP"), 1.0),),
            "NP": ((("Det", "N"), 0.75), (("NP", "PP"), 0.25)),
            "VP": ((("V", "NP"), 0.6), (("VP", "PP"), 0.15), (("sleeps",), 0.25)),
            "PP": ((("P", "NP"), 1.0),),
            "Det": ((("the",), 0.6), (("a",), 0.4)),
            "N": ((("cat",), 0.4), (("dog",), 0.35), (("telescope",), 0.25)),
            "V": ((("saw",), 0.5), (("chased",), 0.5)),
            "P": ((("with",), 0.6), (("near",), 0.4)),
        },
    )


# --- copy, reverse, sort -----------------------------------------------------------------


def sequence_task(
    kind: Literal["copy", "reverse", "sort"], n: int, length: int, vocab_size: int, seed: int
) -> SequenceTask:
    """Return ``x | f(x)`` sequences for ``f`` = copy, reverse or sort.

    ``x`` is ``length`` uniform symbols in ``[0, vocab_size)``, the separator
    ``"|"`` has id ``vocab_size``, and the mask marks the ``length`` answer
    positions. Training on short ``length`` and testing on long tests length
    generalization.

    Parameters
    ----------
    kind
        ``"copy"``, ``"reverse"`` or ``"sort"``.
    n
        Number of sequences.
    length
        Length of ``x``.
    vocab_size
        Number of symbols.
    seed
        Random seed.

    Returns
    -------
    SequenceTask
        ``(n, 2 * length + 1)`` tokens and mask.

    Raises
    ------
    ValueError
        Unknown ``kind``.

    References
    ----------
    Graves, A., Wayne, G. and Danihelka, I. (2014). Neural Turing machines.
    arXiv:1410.5401.

    Examples
    --------
    >>> t = sequence_task("reverse", n=1, length=4, vocab_size=10, seed=0)
    >>> "".join(t.vocab[i] for i in t.tokens[0])
    '8652|2568'
    """
    if kind not in ("copy", "reverse", "sort"):
        raise ValueError(f"kind must be 'copy', 'reverse' or 'sort', not {kind!r}")
    _validation.integer(n, "n", 1)
    _validation.integer(length, "length", 1)
    _validation.integer(vocab_size, "vocab_size", 1)
    _validation.seed(seed)
    x = np.random.default_rng(seed).integers(0, vocab_size, size=(n, length))
    y = x.copy() if kind == "copy" else x[:, ::-1] if kind == "reverse" else np.sort(x, axis=1)
    sep = np.full((n, 1), vocab_size)
    tokens = np.concatenate([x, sep, y], axis=1).astype(np.int64)
    mask = np.zeros(tokens.shape, dtype=bool)
    mask[:, length + 1 :] = True
    vocab = (*(str(i) for i in range(vocab_size)), "|")
    return SequenceTask(tokens=tokens, mask=mask, vocab=vocab)
