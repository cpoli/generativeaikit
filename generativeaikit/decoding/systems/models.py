"""Language models a decoder can query: exact tabular models, n-grams and TinyGPT.

Every decoder in :mod:`generativeaikit.decoding` talks to a model through one method,
``logits(prefix) -> (vocab,)``, the next-token logits after an id prefix. The tabular
models give exact probabilities, so a sampler or a search can be checked by
enumeration; :class:`NGramLM` gives a fast, real model of Shakespeare; and
:class:`GPTLM` wraps a trained :class:`~generativeaikit.neural.TinyGPT`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.decoding.core.base import FloatArray, IntArray
from generativeaikit.decoding.utils import log_softmax

__all__ = [
    "GPTLM",
    "LanguageModel",
    "MarkovLM",
    "NGramLM",
    "TopicLM",
    "enumerate_sequences",
    "random_markov_lm",
    "random_topic_lm",
    "sequence_log_prob",
]


@runtime_checkable
class LanguageModel(Protocol):
    """Anything with a vocabulary size and next-token logits."""

    @property
    def vocab_size(self) -> int:
        """Number of token ids."""
        ...  # pragma: no cover - protocol

    def logits(self, prefix: IntArray) -> FloatArray:
        """Next-token logits ``(vocab_size,)`` after the 1-D id array ``prefix``."""
        ...  # pragma: no cover - protocol


def _prefix(prefix: IntArray) -> IntArray:
    _validation.array(prefix, "prefix", ndim=1, kind="iu")
    return prefix


@dataclass(frozen=True)
class MarkovLM:
    """A first-order Markov chain over tokens: the smallest exact language model.

    Attributes
    ----------
    initial
        Probabilities of the first token ``(V,)``.
    transition
        ``transition[a, b]`` is :math:`P(x_{t+1} = b \\mid x_t = a)`, shape ``(V, V)``.
    """

    initial: FloatArray
    transition: FloatArray

    @property
    def vocab_size(self) -> int:
        """Number of tokens."""
        return int(self.initial.shape[0])

    def logits(self, prefix: IntArray) -> FloatArray:
        """Log probabilities of the next token (already normalised)."""
        p = self.initial if len(_prefix(prefix)) == 0 else self.transition[int(prefix[-1])]
        with np.errstate(divide="ignore"):
            out: FloatArray = np.log(p)
        return out


def random_markov_lm(vocab_size: int, seed: int = 0, concentration: float = 1.0) -> MarkovLM:
    """A :class:`MarkovLM` with Dirichlet(``concentration``) rows.

    Small concentrations give peaked, low-entropy rows; large ones near-uniform rows.

    >>> lm = random_markov_lm(4, seed=0)
    >>> bool(np.allclose(lm.transition.sum(1), 1))
    True
    """
    _validation.integer(vocab_size, "vocab_size", minimum=2)
    _validation.positive(concentration, "concentration")
    rng = np.random.default_rng(seed)
    alpha = np.full(vocab_size, float(concentration))
    return MarkovLM(rng.dirichlet(alpha), rng.dirichlet(alpha, size=vocab_size))


def sequence_log_prob(lm: LanguageModel, prompt: IntArray, continuation: IntArray) -> float:
    """:math:`\\log P(\\text{continuation} \\mid \\text{prompt})` by the chain rule.

    >>> lm = random_markov_lm(3, seed=1)
    >>> p = sum(np.exp(sequence_log_prob(lm, np.array([0]), np.array(s))) for s in
    ...         [(a, b) for a in range(3) for b in range(3)])
    >>> bool(abs(p - 1) < 1e-12)
    True
    """
    seq = np.concatenate([_prefix(prompt), _prefix(continuation)]).astype(np.int64)
    total = 0.0
    for i in range(len(prompt), len(seq)):
        total += float(log_softmax(lm.logits(seq[:i]))[seq[i]])
    return total


def enumerate_sequences(
    lm: LanguageModel, prompt: IntArray, length: int
) -> tuple[IntArray, FloatArray]:
    """Every continuation of ``length`` tokens and its exact probability.

    Returns ``(sequences, probs)`` with shapes ``(V**length, length)`` and
    ``(V**length,)``, in lexicographic order. Only for tiny vocabularies.
    """
    _validation.integer(length, "length", minimum=1)
    seqs = np.array(list(itertools.product(range(lm.vocab_size), repeat=length)), np.int64)
    probs = np.exp([sequence_log_prob(lm, prompt, s) for s in seqs])
    return seqs, probs


@dataclass(frozen=True)
class NGramLM:
    """An interpolated character n-gram model.

    The probability of the next token mixes counts at every order down to add-one
    unigrams,

    .. math::

       p_n(x \\mid c) = \\frac{N(c, x) + \\beta\\, p_{n-1}(x \\mid c')}{N(c) + \\beta},

    where :math:`c'` drops the oldest token of :math:`c` (Jelinek and Mercer, 1980,
    with a count-dependent weight). Counts are stored sparsely as sorted n-gram codes.

    Attributes
    ----------
    order
        The longest n-gram, ``n``.
    beta
        Weight of the lower order.
    codes, counts
        For each order ``k = 1..n``, the sorted base-``V`` codes of the observed
        k-grams and how often each occurs.
    """

    vocab: int
    order: int
    beta: float
    codes: tuple[IntArray, ...]
    counts: tuple[FloatArray, ...]

    @property
    def vocab_size(self) -> int:
        """Number of tokens."""
        return self.vocab

    @classmethod
    def fit(cls, ids: IntArray, vocab_size: int, order: int, beta: float = 1.0) -> NGramLM:
        """Count every k-gram of ``ids`` for ``k = 1..order``.

        >>> lm = NGramLM.fit(np.array([0, 1, 0, 1, 0]), 2, order=2)
        >>> np.exp(lm.logits(np.array([0]))).round(3).tolist()
        [0.19, 0.81]
        """
        _validation.array(ids, "ids", ndim=1, kind="iu")
        _validation.integer(order, "order", minimum=1)
        _validation.positive(beta, "beta")
        if (vocab_size + 1) ** order >= 2**62:
            raise ValueError("vocab_size ** order overflows int64 codes")
        ids = ids.astype(np.int64)
        codes, counts = [], []
        for k in range(1, order + 1):
            n = len(ids) - k + 1
            code = np.zeros(max(n, 0), dtype=np.int64)
            for j in range(k):
                code = code * vocab_size + ids[j : j + n]
            u, c = np.unique(code, return_counts=True)
            codes.append(u)
            counts.append(c.astype(np.float64))
        return cls(vocab_size, order, float(beta), tuple(codes), tuple(counts))

    def _counts(self, context: IntArray) -> FloatArray:
        k = len(context) + 1
        c = 0
        for t in context:
            c = c * self.vocab + int(t)
        lo, hi = c * self.vocab, (c + 1) * self.vocab
        codes = self.codes[k - 1]
        a, b = np.searchsorted(codes, [lo, hi])
        out = np.zeros(self.vocab)
        out[codes[a:b] - lo] = self.counts[k - 1][a:b]
        return out

    def logits(self, prefix: IntArray) -> FloatArray:
        """Log probabilities of the next token after ``prefix`` (already normalised)."""
        _prefix(prefix)
        counts = self._counts(prefix[:0])
        p = (counts + 1) / (counts.sum() + self.vocab)
        for k in range(1, min(self.order - 1, len(prefix)) + 1):
            counts = self._counts(prefix[len(prefix) - k :])
            p = (counts + self.beta * p) / (counts.sum() + self.beta)
        out: FloatArray = np.log(p)
        return out


class GPTLM:
    """A :class:`~generativeaikit.neural.TinyGPT` as a :class:`LanguageModel`.

    The model sees the last ``context`` tokens of the prefix, as in
    :meth:`~generativeaikit.neural.TinyGPT.generate`. The prefix must not be empty.
    """

    def __init__(self, model: neural.TinyGPT) -> None:
        self.model = model

    @property
    def vocab_size(self) -> int:
        """Number of tokens."""
        return self.model.config.vocab

    def logits(self, prefix: IntArray) -> FloatArray:
        """Logits of the next token."""
        if len(_prefix(prefix)) == 0:
            raise ValueError("GPTLM needs a non-empty prefix")
        window = prefix[-self.model.config.context :]
        with neural.no_grad():
            out: FloatArray = self.model(window[None].astype(np.int64)).data[0, -1]
        return out


@dataclass(frozen=True)
class TopicLM:
    """A mixture of Markov chains, one per topic, with topic markers as prompts.

    Ids ``0..n_words-1`` are words; id ``n_words + k`` is the marker of topic ``k``.
    A prefix that starts with a marker continues that topic's chain. Any other prefix
    gets the exact Bayesian mixture: topic posteriors given the words so far weight each
    chain's next-word probabilities. Markers never follow (their logits are ``-inf``),
    which makes the model a clean test bed for prompt-conditioned decoding.

    Attributes
    ----------
    prior
        Topic probabilities ``(K,)``.
    initial
        First-word probabilities per topic ``(K, W)``.
    transition
        Word transitions per topic ``(K, W, W)``.
    """

    prior: FloatArray
    initial: FloatArray
    transition: FloatArray

    @property
    def n_topics(self) -> int:
        """Number of topics ``K``."""
        return int(self.prior.shape[0])

    @property
    def n_words(self) -> int:
        """Number of words ``W``."""
        return int(self.initial.shape[1])

    @property
    def vocab_size(self) -> int:
        """Words plus topic markers."""
        return self.n_words + self.n_topics

    def posterior(self, words: IntArray) -> FloatArray:
        """:math:`P(\\text{topic} \\mid \\text{words})` ``(K,)`` for a marker-free sequence."""
        _prefix(words)
        if np.any(words >= self.n_words):
            raise ValueError("posterior takes words only, without topic markers")
        log_post = np.log(self.prior)
        if len(words):
            log_post = log_post + np.log(self.initial[:, words[0]])
            for a, b in itertools.pairwise(words):
                log_post = log_post + np.log(self.transition[:, a, b])
        out: FloatArray = np.exp(log_softmax(log_post))
        return out

    def logits(self, prefix: IntArray) -> FloatArray:
        """Log probabilities of the next token (markers get ``-inf``)."""
        _prefix(prefix)
        if len(prefix) and prefix[0] >= self.n_words:
            topic, words = int(prefix[0]) - self.n_words, prefix[1:]
            weights = np.eye(self.n_topics)[topic]
        else:
            words = prefix
            weights = self.posterior(words)
        if np.any(words >= self.n_words):
            raise ValueError("a topic marker may only open the prefix")
        rows = self.initial if len(words) == 0 else self.transition[:, int(words[-1])]
        out = np.full(self.vocab_size, -np.inf)
        out[: self.n_words] = np.log(weights @ rows)
        return out


def random_topic_lm(
    n_topics: int, n_words: int, seed: int = 0, concentration: float = 0.3
) -> TopicLM:
    """A :class:`TopicLM` with a uniform prior and Dirichlet(``concentration``) rows."""
    _validation.integer(n_topics, "n_topics", minimum=1)
    _validation.integer(n_words, "n_words", minimum=2)
    _validation.positive(concentration, "concentration")
    rng = np.random.default_rng(seed)
    alpha = np.full(n_words, float(concentration))
    return TopicLM(
        np.full(n_topics, 1 / n_topics),
        rng.dirichlet(alpha, size=n_topics),
        rng.dirichlet(alpha, size=(n_topics, n_words)),
    )
