"""Frozen result dataclasses shared by :mod:`generativeaikit.ngrams`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

__all__ = [
    "BrownClustering",
    "ClassBigramModel",
    "Collocations",
    "ContextStats",
    "EntropyBounds",
    "GoodTuringEstimate",
    "InfiniGramResult",
    "LanguageModel",
    "MarkovChain",
    "ModelLevel",
    "NGramCounts",
    "NGramModel",
    "NGramTable",
    "NPLM",
    "NPLMTraining",
    "PitmanYorResult",
    "SmoothingComparison",
    "SuffixArray",
    "Vocabulary",
    "ZipfFit",
]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = FloatArray = np.ndarray


@dataclass(frozen=True)
class Vocabulary:
    """An ordered token list; out-of-vocabulary tokens map to id 0.

    Attributes
    ----------
    tokens : tuple of str
        The tokens, ``tokens[0]`` being the unknown-word token.
    """

    tokens: tuple[str, ...]
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.tokens:
            raise ValueError("a vocabulary needs at least the unknown-word token")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("vocabulary tokens must be distinct")
        object.__setattr__(self, "_index", {t: i for i, t in enumerate(self.tokens)})

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, tokens: Iterable[str]) -> IntArray:
        """Map tokens to ids, unknown ones to 0."""
        return np.fromiter((self._index.get(t, 0) for t in tokens), dtype=np.int64)

    def decode(self, ids: Sequence[int] | IntArray) -> list[str]:
        """Map ids back to tokens."""
        return [self.tokens[int(i)] for i in ids]


@dataclass(frozen=True)
class NGramTable:
    """The distinct n-grams of one order and how often each occurred.

    Attributes
    ----------
    order
        The ``n`` of the n-grams.
    keys
        Sorted n-gram codes: :math:`\\sum_i w_i V^{n-i}` for the n-gram
        :math:`w_1 \\dots w_n` over a vocabulary of size :math:`V`.
    counts
        The count of each key (or, for a continuation table, the number of
        distinct words seen before it).
    """

    order: int
    keys: IntArray
    counts: IntArray

    @property
    def total(self) -> int:
        """The sum of all counts."""
        return int(self.counts.sum())

    def counts_of_counts(self, r_max: int) -> IntArray:
        """:math:`N_r`, the number of distinct n-grams seen exactly ``r`` times, for r = 0..r_max.

        ``N_0`` is always 0 here: unseen n-grams are not stored.
        """
        return np.bincount(np.minimum(self.counts, r_max + 1), minlength=r_max + 2)[: r_max + 1]


@dataclass(frozen=True)
class NGramCounts:
    """N-gram counts of every order from 1 to :attr:`order` over one token stream.

    Attributes
    ----------
    vocab_size
        The vocabulary size :math:`V`.
    tables : tuple of ~generativeaikit.ngrams.core.base.NGramTable
        ``tables[n - 1]`` holds the n-grams of order ``n``.
    """

    vocab_size: int
    tables: tuple[NGramTable, ...]

    @property
    def order(self) -> int:
        """The highest order counted."""
        return len(self.tables)


@dataclass(frozen=True)
class ContextStats:
    """Per-context statistics of an n-gram table (see
    :func:`~generativeaikit.ngrams.systems.counts.context_stats`).

    Attributes
    ----------
    keys
        Sorted codes of the (n - 1)-token contexts.
    totals
        :math:`c(h)`, the summed count of each context's n-grams.
    types
        :math:`N_{1+}(h\\,\\bullet)`, its number of distinct continuations.
    n1, n2, n3plus
        Its continuations seen once, twice, and three or more times.
    """

    keys: IntArray
    totals: IntArray
    types: IntArray
    n1: IntArray
    n2: IntArray
    n3plus: IntArray


@runtime_checkable
class LanguageModel(Protocol):
    """A model of :math:`P(w \\mid h)` for a fixed-length history ``h``.

    Every smoothing method in :mod:`generativeaikit.ngrams` implements it, so
    :func:`~generativeaikit.ngrams.systems.perplexity.perplexity` scores all of them
    the same way.
    """

    @property
    def order(self) -> int:
        """The model's n; it conditions on ``order - 1`` previous tokens."""

    @property
    def vocab_size(self) -> int:
        """The number of token ids."""

    def prob(self, contexts: IntArray, words: IntArray) -> FloatArray:
        """Return :math:`P(w_i \\mid h_i)` for ``contexts`` of shape ``(m, order - 1)``."""


def _find(keys: IntArray, query: IntArray) -> tuple[IntArray, npt.NDArray[np.bool_]]:
    """Index of each query in sorted ``keys`` (clipped) and whether it is there."""
    if keys.size == 0:
        return np.zeros(query.shape, dtype=np.int64), np.zeros(query.shape, dtype=bool)
    idx = np.minimum(np.searchsorted(keys, query), keys.size - 1)
    return idx, keys[idx] == query


def _codes(rows: IntArray, vocab_size: int) -> IntArray:
    powers = vocab_size ** np.arange(rows.shape[1] - 1, -1, -1, dtype=np.int64)
    return np.asarray(np.asarray(rows, dtype=np.int64) @ powers, dtype=np.int64)


@dataclass(frozen=True)
class ModelLevel:
    r"""One order of a count-based model: a value per seen n-gram, a weight per seen context.

    In a back-off model, :math:`P_n(w \mid h) = v(hw)` when :math:`hw` was seen
    and :math:`\alpha(h)\,P_{n-1}(w \mid h')` otherwise. In an interpolated
    model, :math:`P_n(w \mid h) = v(hw) + \gamma(h)\,P_{n-1}(w \mid h')` with
    :math:`v = 0` for unseen n-grams. :math:`h'` drops the oldest token of
    :math:`h`, and below the lowest level sits the uniform distribution.

    Attributes
    ----------
    order
        The n of this level.
    keys, values
        Sorted n-gram codes and their :math:`v(hw)`.
    context_keys, weights
        Sorted context codes and their :math:`\alpha(h)` or :math:`\gamma(h)`.
    unseen_weight
        The weight of a context not in ``context_keys`` (1 for every
        normalized model: an unseen context passes everything down).
    """

    order: int
    keys: IntArray
    values: FloatArray
    context_keys: IntArray
    weights: FloatArray
    unseen_weight: float = 1.0


@dataclass(frozen=True)
class NGramModel:
    """A count-based n-gram language model: a stack of :class:`ModelLevel` objects.

    Every smoothing method in :mod:`generativeaikit.ngrams.systems.smoothing` returns
    one. With no levels it is the uniform model.

    Attributes
    ----------
    name
        The smoothing method.
    vocab_size
        The vocabulary size :math:`V`.
    levels : tuple of ~generativeaikit.ngrams.core.base.ModelLevel
        Levels in increasing order.
    backoff
        ``True`` for back-off (Katz, stupid backoff, Good-Turing), ``False``
        for interpolation (additive, Jelinek-Mercer, Kneser-Ney).
    """

    name: str
    vocab_size: int
    levels: tuple[ModelLevel, ...]
    backoff: bool = False

    @property
    def order(self) -> int:
        """The highest level's order (1 for the uniform model)."""
        return self.levels[-1].order if self.levels else 1

    def prob(self, contexts: IntArray, words: IntArray) -> FloatArray:
        """Return :math:`P(w_i \\mid h_i)` for contexts of shape ``(m, order - 1)``."""
        contexts = np.asarray(contexts, dtype=np.int64).reshape(len(words), -1)
        words = np.asarray(words, dtype=np.int64)
        p = np.full(words.shape, 1.0 / self.vocab_size)
        k = contexts.shape[1]
        for level in self.levels:
            ctx = _codes(contexts[:, k - (level.order - 1) :], self.vocab_size)
            idx, seen = _find(level.keys, ctx * self.vocab_size + words)
            cidx, cseen = _find(level.context_keys, ctx)
            weight = np.where(cseen, level.weights[cidx], level.unseen_weight)
            value = np.where(seen, level.values[idx], 0.0)
            p = np.where(seen, value, weight * p) if self.backoff else value + weight * p
        return p


@dataclass(frozen=True)
class GoodTuringEstimate:
    r"""Simple Good-Turing adjusted counts (Gale and Sampson, 1995).

    Attributes
    ----------
    r
        The counts :math:`r` that occur.
    n_r
        :math:`N_r`, how many types were seen exactly :math:`r` times.
    r_star
        The adjusted counts :math:`r^*`, renormalized so the seen types share
        :math:`1 - p_0` of the mass.
    p0
        :math:`N_1 / N`, the probability of all unseen types together.
    slope, intercept
        The least-squares line :math:`\log Z_r = a + b \log r` used where
        :math:`N_{r+1}` is too noisy.
    """

    r: IntArray
    n_r: IntArray
    r_star: FloatArray
    p0: float
    slope: float
    intercept: float


@dataclass(frozen=True)
class SmoothingComparison:
    """Validation perplexity of several smoothing methods at several training sizes.

    Attributes
    ----------
    methods : tuple of str
        Method names.
    train_sizes
        Training tokens used for each column.
    perplexity
        Shape ``(len(methods), len(train_sizes))``.
    """

    methods: tuple[str, ...]
    train_sizes: IntArray
    perplexity: FloatArray


@dataclass(frozen=True)
class MarkovChain:
    """A first-order Markov chain estimated from a symbol stream.

    Attributes
    ----------
    counts
        ``counts[i, j]``, how often symbol ``j`` followed symbol ``i``.
    transition
        Row-stochastic :math:`P(j \\mid i)` (uniform rows for unseen symbols).
    stationary
        The stationary distribution :math:`\\pi = \\pi P`.
    """

    counts: IntArray
    transition: FloatArray
    stationary: FloatArray


@dataclass(frozen=True)
class ZipfFit:
    r"""A least-squares line :math:`\log f = \log C - s \log r` through a rank-frequency curve.

    Attributes
    ----------
    ranks, frequencies
        Ranks 1, 2, ... and the sorted counts.
    exponent
        :math:`s` (close to 1 for word counts).
    constant
        :math:`C`, the fitted frequency at rank 1.
    """

    ranks: IntArray
    frequencies: IntArray
    exponent: float
    constant: float


@dataclass(frozen=True)
class EntropyBounds:
    r"""Shannon's 1951 bounds on entropy from the ranks of a predictor's guesses.

    Attributes
    ----------
    rank_frequencies
        :math:`q_i`, the fraction of symbols guessed right at guess ``i``
        (``rank_frequencies[0]`` is :math:`q_1`).
    upper
        :math:`-\sum_i q_i \log_2 q_i` bits per symbol.
    lower
        :math:`\sum_i i\,(q_i - q_{i+1}) \log_2 i` bits per symbol.
    """

    rank_frequencies: FloatArray
    upper: float
    lower: float


@dataclass(frozen=True)
class Collocations:
    r"""Church and Hanks' association ratios of ordered word pairs.

    Attributes
    ----------
    pairs
        ``(m, 2)`` word ids ``(x, y)``, ``y`` within the window after ``x``.
    counts
        :math:`f(x, y)`, how often each pair occurred.
    pmi
        :math:`\log_2 \frac{N f(x, y)}{f(x) f(y)}`, sorted in decreasing order.
    """

    pairs: IntArray
    counts: IntArray
    pmi: FloatArray


@dataclass(frozen=True)
class SuffixArray:
    """A token stream and the start positions of its suffixes in sorted order.

    Attributes
    ----------
    tokens
        The indexed token ids.
    positions
        ``positions[i]`` is where the ``i``-th smallest suffix starts.
    """

    tokens: IntArray
    positions: IntArray


@dataclass(frozen=True)
class InfiniGramResult:
    r"""Unbounded-n predictions from the longest context suffix found in the corpus.

    Attributes
    ----------
    effective_n
        :math:`1 +` the length of the longest suffix of each history that
        occurs (followed by a token) in the corpus.
    prob
        :math:`P_\infty(w \mid h) = c(h' w) / c(h')` of the true next token.
    count
        :math:`c(h')`, the occurrences of that longest suffix.
    prediction
        The most frequent continuation of :math:`h'`.
    """

    effective_n: IntArray
    prob: FloatArray
    count: IntArray
    prediction: IntArray


@dataclass(frozen=True)
class BrownClustering:
    """Word classes from Brown et al.'s greedy mutual-information merging.

    Attributes
    ----------
    clusters
        The class of every word id, -1 for words left out.
    n_clusters
        The number of classes.
    merges
        ``(n_clusters - 1, 2)`` class pairs merged after the last word was
        added, in order: the top of Brown's binary hierarchy.
    mutual_information
        The average mutual information (bits) of adjacent classes after each
        word was added.
    """

    clusters: IntArray
    n_clusters: int
    merges: IntArray
    mutual_information: FloatArray


@dataclass(frozen=True)
class ClassBigramModel:
    r"""Brown's class bigram model :math:`P(w \mid v) = P(w \mid c_w)\, P(c_w \mid c_v)`.

    Attributes
    ----------
    clusters
        The class of every word id (all classes non-negative).
    emission
        :math:`P(w \mid c_w)` for every word id.
    transition
        :math:`P(c' \mid c)`, row-stochastic.
    """

    clusters: IntArray
    emission: FloatArray
    transition: FloatArray

    @property
    def order(self) -> int:
        """Always 2; the model conditions on the previous word."""
        return 2

    @property
    def vocab_size(self) -> int:
        """The number of word ids."""
        return len(self.clusters)

    def prob(self, contexts: IntArray, words: IntArray) -> FloatArray:
        """Return :math:`P(w_i \\mid v_i)` for contexts of shape ``(m, 1)``."""
        prev = np.asarray(contexts, dtype=np.int64).reshape(len(words), -1)[:, -1]
        words = np.asarray(words, dtype=np.int64)
        c = self.clusters
        return np.asarray(self.emission[words] * self.transition[c[prev], c[words]])


def _softmax(logits: FloatArray) -> FloatArray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=1, keepdims=True))


@dataclass(frozen=True)
class NPLM:
    r"""Bengio et al.'s neural probabilistic language model.

    With :math:`x` the concatenated embeddings :math:`C(w_{t-n+1}), \dots, C(w_{t-1})`,

    .. math::

       y = b + W x + U \tanh(d + H x), \qquad P(w_t \mid h) = \operatorname{softmax}(y)_{w_t}.

    The same class holds gradients (see
    :func:`~generativeaikit.ngrams.systems.nplm.nplm_gradients`).

    Attributes
    ----------
    C
        ``(V, m)`` word embeddings.
    H, d
        ``(h, (n - 1) m)`` hidden weights and ``(h,)`` hidden bias.
    U, b
        ``(V, h)`` output weights and ``(V,)`` output bias.
    W : numpy.ndarray or None
        ``(V, (n - 1) m)`` direct connections, or ``None``.
    """

    C: FloatArray
    H: FloatArray
    d: FloatArray
    U: FloatArray
    b: FloatArray
    W: FloatArray | None = None

    @property
    def order(self) -> int:
        """The model's n; ``H`` reads ``order - 1`` embeddings."""
        return int(self.H.shape[1] // self.C.shape[1]) + 1

    @property
    def vocab_size(self) -> int:
        """The number of word ids."""
        return int(self.C.shape[0])

    @property
    def n_params(self) -> int:
        """The number of free parameters."""
        arrays = (self.C, self.H, self.d, self.U, self.b, self.W)
        return sum(int(a.size) for a in arrays if a is not None)

    def logits(self, contexts: IntArray) -> FloatArray:
        """The scores :math:`y` for contexts of shape ``(m, order - 1)``."""
        x = self.C[np.asarray(contexts, dtype=np.int64)].reshape(len(contexts), -1)
        y = self.b + np.tanh(self.d + x @ self.H.T) @ self.U.T
        if self.W is not None:
            y = y + x @ self.W.T
        return np.asarray(y)

    def prob(self, contexts: IntArray, words: IntArray) -> FloatArray:
        """Return :math:`P(w_i \\mid h_i)` for contexts of shape ``(m, order - 1)``."""
        words = np.asarray(words, dtype=np.int64)
        contexts = np.asarray(contexts, dtype=np.int64).reshape(len(words), -1)
        unique, row = np.unique(contexts, axis=0, return_inverse=True)  # one softmax per context
        return _softmax(self.logits(unique))[row.reshape(-1), words]


@dataclass(frozen=True)
class NPLMTraining:
    """A trained :class:`NPLM` and its training curve.

    Attributes
    ----------
    model
        The final parameters.
    losses
        Mini-batch cross-entropy (nats) at every step.
    """

    model: NPLM
    losses: FloatArray


@dataclass(frozen=True)
class PitmanYorResult:
    """A hierarchical Pitman-Yor language model after Gibbs sampling.

    Attributes
    ----------
    model
        The predictive distribution of the final seating, as an interpolated
        :class:`NGramModel`.
    discounts, strengths
        ``(sweeps + 1, order)``: :math:`d_m` and :math:`\\theta_m` for each
        context length ``m`` after seating and after every sweep.
    tables
        ``(sweeps + 1,)``: the total number of tables in all restaurants.
    """

    model: NGramModel
    discounts: FloatArray
    strengths: FloatArray
    tables: IntArray
