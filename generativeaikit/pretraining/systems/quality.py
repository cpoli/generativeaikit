"""Filters for web text: hand-written rules, language-model perplexity and a classifier.

:func:`web_documents` mixes real prose with five kinds of junk, so that each filter can be
scored on what it keeps. :func:`quality_rules` is the C4 and Gopher approach,
:class:`NGramPerplexity` is CCNet's and :class:`QualityClassifier` that of FineWeb-Edu and
DataComp-LM.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from generativeaikit import _validation, datasets
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import FloatArray, IntArray, WebDocuments

__all__ = [
    "JUNK_KINDS",
    "NGramPerplexity",
    "QualityClassifier",
    "quality_rules",
    "web_documents",
]

JUNK_KINDS = ("symbols", "table", "menu", "shuffled", "spam")
"""The kinds of junk that :func:`web_documents` mixes with prose."""

_STOP_WORDS = frozenset(("the", "be", "to", "of", "and", "that", "have", "with"))
_MENU = ("home", "about", "contact", "login", "search", "cart", "help", "news", "terms", "next")
_SPAM = ("buy", "cheap", "best", "offer", "now", "the", "free", "to", "win", "deal", "click", "and")


def web_documents(
    n: int, junk: float = 0.5, length: int = 240, seed: int = DEFAULT_SEED
) -> WebDocuments:
    """A synthetic web crawl: passages of Shakespeare mixed with junk.

    The junk comes in equal parts of :data:`JUNK_KINDS`: random ``symbols``; a ``table`` of
    numbers; a ``menu`` of repeated links; prose with its words ``shuffled``; and ``spam``,
    random advertising words with stop words among them.

    Parameters
    ----------
    n
        Number of documents.
    junk
        Fraction of junk documents.
    length
        Characters per document.
    seed
        Seed of the random draws.

    Returns
    -------
    generativeaikit.pretraining.core.base.WebDocuments
        The texts in random order, and the kind of each: ``"prose"`` or a junk kind.

    Examples
    --------
    >>> web = generativeaikit.pretraining.web_documents(10, junk=0.5, seed=0)
    >>> sorted(set(web.kinds)), int(web.is_prose.sum())
    (['menu', 'prose', 'shuffled', 'spam', 'symbols', 'table'], 5)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(length, "length", minimum=20)
    _validation.probability(junk, "junk")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    corpus = datasets.shakespeare("train")
    symbols = sorted(set(corpus) - set("\n"))

    def prose() -> str:
        start = int(rng.integers(0, len(corpus) - length))
        return corpus[start : start + length]

    def make(kind: str) -> str:
        if kind == "prose":
            return prose()
        if kind == "symbols":
            return "".join(rng.choice(symbols, length))
        if kind == "table":
            rows = (" ".join(map(str, rng.integers(0, 1000, 6))) for _ in range(length // 8))
            return "\n".join(rows)[:length]
        if kind == "menu":
            line = " ".join(rng.choice(_MENU, 5, replace=False))
            return "\n".join([line] * (length // len(line) + 1))[:length]
        if kind == "shuffled":
            return " ".join(rng.permutation(prose().split()))[:length]
        return " ".join(rng.choice(_SPAM, length // 3))[:length]

    n_junk = round(junk * n)
    kinds = ["prose"] * (n - n_junk) + [JUNK_KINDS[i % len(JUNK_KINDS)] for i in range(n_junk)]
    kinds = [kinds[i] for i in rng.permutation(n)]
    return WebDocuments(tuple(make(kind) for kind in kinds), tuple(kinds))


def quality_rules(text: str) -> dict[str, bool]:
    """Which hand-written quality rules a document passes.

    Parameters
    ----------
    text
        The document.

    Returns
    -------
    dict of str to bool
        ``word_length``: the mean word has 3 to 10 characters. ``alphabetic``: at least 80%
        of the words contain a letter. ``stop_words``: at least two different words out of
        "the, be, to, of, and, that, have, with" occur. ``repetition``: at most 30% of the
        lines repeat an earlier one.

    Notes
    -----
    The first three are rules of Gopher's filter with their published thresholds; the last
    is the repetition rule in its simplest form. Gopher also asks for 50 to 100,000 words.

    References
    ----------
    J. W. Rae et al., "Scaling language models: methods, analysis & insights from training
    Gopher", arXiv:2112.11446, 2021, appendix A.1.1; C. Raffel et al., "Exploring the limits
    of transfer learning with a unified text-to-text transformer", *JMLR* 21, 2020, sec. 2.2.

    Examples
    --------
    >>> generativeaikit.pretraining.quality_rules("10 20 30 40\\n10 20 30 40")
    {'word_length': False, 'alphabetic': False, 'stop_words': False, 'repetition': False}
    """
    words = text.split()
    lines = [line for line in text.splitlines() if line.strip()]
    mean = float(np.mean([len(w) for w in words])) if words else 0.0
    letters = sum(any(c.isalpha() for c in w) for w in words)
    found = _STOP_WORDS.intersection(re.findall(r"[a-z]+", text.lower()))
    return {
        "word_length": 3 <= mean <= 10,
        "alphabetic": bool(words) and letters >= 0.8 * len(words),
        "stop_words": len(found) >= 2,
        "repetition": bool(lines) and 1 - len(set(lines)) / len(lines) <= 0.3,
    }


class NGramPerplexity:
    r"""An interpolated n-gram model that scores documents by perplexity, as in CCNet.

    .. math:: p_k(c \mid h_k) = \frac{N(h_k c) + \kappa\, p_{k-1}(c \mid h_{k-1})}
        {N(h_k) + \kappa}

    where :math:`h_k` is the last :math:`k - 1` tokens and :math:`p_0` is uniform.

    Parameters
    ----------
    ids
        1-D token ids of the trusted reference text.
    vocab
        Vocabulary size.
    order
        Length of the longest n-gram, context included.
    kappa
        Weight :math:`\kappa` of the shorter context.

    Raises
    ------
    ValueError
        The n-grams are too long to index with 64-bit integers.

    References
    ----------
    G. Wenzek et al., "CCNet: extracting high quality monolingual datasets from web crawl
    data", arXiv:1911.00359, 2019.

    Examples
    --------
    >>> lm = generativeaikit.pretraining.NGramPerplexity(np.tile([0, 1, 2], 100), 3, order=2)
    >>> bool(lm.perplexity(np.array([0, 1, 2, 0])) < lm.perplexity(np.array([0, 0, 0, 0])))
    True
    """

    def __init__(self, ids: IntArray, vocab: int, order: int = 4, kappa: float = 2.0) -> None:
        _validation.array(ids, "ids", ndim=1, kind="iu")
        _validation.integer(vocab, "vocab", minimum=1)
        _validation.integer(order, "order", minimum=1)
        _validation.positive(kappa, "kappa")
        if order * np.log2(vocab) >= 63:
            raise ValueError(f"{order}-grams over {vocab} symbols do not fit in 64 bits")
        self.vocab, self.order, self.kappa = vocab, order, kappa
        self._grams = [
            np.unique(self._codes(ids, k), return_counts=True) for k in range(1, order + 1)
        ]
        self._contexts = [
            np.unique(self._codes(ids, k) // vocab, return_counts=True) for k in range(1, order + 1)
        ]

    def _codes(self, ids: IntArray, k: int) -> IntArray:
        """Every k-gram of ``ids`` as one integer."""
        ids = np.asarray(ids, dtype=np.int64)
        out = np.zeros(max(0, len(ids) - k + 1), dtype=np.int64)
        for j in range(k):
            out = out * self.vocab + ids[j : j + len(out)]
        return out

    @staticmethod
    def _count(table: tuple[IntArray, IntArray], codes: IntArray) -> IntArray:
        keys, counts = table
        at = np.minimum(np.searchsorted(keys, codes), len(keys) - 1)
        out: IntArray = np.where(keys[at] == codes, counts[at], 0)
        return out

    def perplexity(self, ids: IntArray) -> float:
        """Perplexity per token of one document.

        Parameters
        ----------
        ids
            1-D token ids.

        Returns
        -------
        float
            ``exp`` of the mean negative log-likelihood; between 1 and infinity, lower for
            text that resembles the reference.
        """
        _validation.array(ids, "ids", ndim=1, kind="iu")
        p = np.full(len(ids), 1.0 / self.vocab)
        for k in range(1, self.order + 1):
            codes = self._codes(ids, k)
            n_gram = self._count(self._grams[k - 1], codes)
            n_context = self._count(self._contexts[k - 1], codes // self.vocab)
            # The first k - 1 tokens have no context this long and keep the shorter one.
            p[k - 1 :] = (n_gram + self.kappa * p[k - 1 :]) / (n_context + self.kappa)
        return float(np.exp(-np.mean(np.log(p))))


class QualityClassifier:
    """Logistic regression on hashed character n-grams, trained on labelled documents.

    Parameters
    ----------
    texts
        Training documents.
    labels
        1 for a document worth keeping and 0 for junk.
    order
        Length of the character n-grams.
    buckets
        Number of hash buckets, which is the number of features.
    ridge
        L2 penalty on the weights.
    steps
        Newton steps of the fit.

    References
    ----------
    G. Penedo et al., "The FineWeb datasets: decanting the web for the finest text data at
    scale", arXiv:2406.17557, 2024; J. Li et al., "DataComp-LM: in search of the next
    generation of training sets for language models", arXiv:2406.11794, 2024.

    Examples
    --------
    >>> clf = generativeaikit.pretraining.QualityClassifier(
    ...     ["to be or not to be", "buy now buy now"], [1, 0], buckets=64)
    >>> (clf.score(["not to be", "buy buy"]) > 0.5).tolist()
    [True, False]
    """

    def __init__(
        self,
        texts: Sequence[str],
        labels: ArrayLike,
        order: int = 3,
        buckets: int = 512,
        ridge: float = 0.01,
        steps: int = 8,
    ) -> None:
        _validation.integer(order, "order", minimum=1)
        _validation.integer(buckets, "buckets", minimum=2)
        _validation.integer(steps, "steps", minimum=1)
        _validation.positive(ridge, "ridge")
        y = np.asarray(labels, dtype=float)
        if len(texts) != len(y):
            raise ValueError(f"{len(y)} labels for {len(texts)} texts")
        self.order, self.buckets = order, buckets
        X = self._features(texts)
        w = np.zeros(X.shape[1])
        penalty = ridge * np.eye(len(w))
        for _ in range(steps):
            p = 1 / (1 + np.exp(-X @ w))
            H = (X.T * (p * (1 - p))) @ X / len(y) + penalty
            w = w - np.linalg.solve(H, X.T @ (p - y) / len(y) + penalty @ w)
        self.weights = w

    def _features(self, texts: Sequence[str]) -> FloatArray:
        X = np.zeros((len(texts), self.buckets + 1))
        X[:, -1] = 1
        for i, text in enumerate(texts):
            codes = np.array([ord(c) for c in text], dtype=np.int64)
            n = len(codes) - self.order + 1
            if n < 1:
                continue
            h = np.zeros(n, dtype=np.int64)
            for j in range(self.order):
                h = (h * 1000003 + codes[j : j + n]) % 2147483647
            counts = np.bincount(h % self.buckets, minlength=self.buckets)
            X[i, :-1] = counts / np.linalg.norm(counts)
        return X

    def score(self, texts: Sequence[str]) -> FloatArray:
        """Probability that each document is worth keeping.

        Parameters
        ----------
        texts
            The documents.

        Returns
        -------
        numpy.ndarray
            One probability per document.
        """
        out: FloatArray = 1 / (1 + np.exp(-self._features(texts) @ self.weights))
        return out
