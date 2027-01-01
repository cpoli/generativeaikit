r"""Markov chains of letters (Markov, 1913) and Shannon's approximations to English (1948).

Markov counted 20,000 letters of *Eugene Onegin* and showed that whether a
letter is a vowel depends on the letter before it: the first application of
what became Markov chains. Shannon sampled from letter and word n-gram
statistics to show text becoming more English-like as the order grows.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.ngrams.core.base import FloatArray, IntArray, LanguageModel, MarkovChain

__all__ = ["VOWELS", "generate", "markov_chain", "stationary_distribution", "vowel_consonant"]


VOWELS = "aeiou"
"""str: The letters counted as vowels by :func:`vowel_consonant` (``y`` is a consonant)."""


def vowel_consonant(text: str) -> IntArray:
    """Reduce text to Markov's two states: 1 for a vowel, 0 for a consonant.

    Everything that is not a letter is dropped, as Markov dropped spaces and
    punctuation.

    Parameters
    ----------
    text
        The text to reduce.

    Returns
    -------
    numpy.ndarray
        One 0 or 1 per letter of ``text``.

    Examples
    --------
    >>> vowel_consonant("To be!").tolist()
    [0, 1, 0, 1]
    """
    letters = [c for c in text.lower() if "a" <= c <= "z"]
    return np.array([c in VOWELS for c in letters], dtype=np.int64)


def stationary_distribution(transition: FloatArray) -> FloatArray:
    r"""The distribution :math:`\pi` with :math:`\pi P = \pi`, from the leading left eigenvector.

    Parameters
    ----------
    transition
        ``(n, n)`` transition probabilities :math:`P_{ij} = P(j \mid i)`; each row
        sums to 1.

    Returns
    -------
    numpy.ndarray
        ``(n,)``, the long-run fraction of time in each state; sums to 1.

    Examples
    --------
    >>> stationary_distribution(np.array([[0.9, 0.1], [0.5, 0.5]])).round(4).tolist()
    [0.8333, 0.1667]
    """
    P = _validation.array(transition, "transition", ndim=2, finite=True)
    if P.shape[0] != P.shape[1]:
        raise ValueError("transition must be square")
    values, vectors = np.linalg.eig(P.T)
    v = np.real(vectors[:, np.argmin(np.abs(values - 1))])
    return np.asarray(v / v.sum(), dtype=np.float64)


def markov_chain(states: IntArray, n_states: int) -> MarkovChain:
    r"""Estimate a first-order chain :math:`P(j \mid i) = c(ij) / c(i\,\bullet)` from a stream.

    Parameters
    ----------
    states
        Symbols in ``[0, n_states)``.
    n_states
        The number of symbols.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.MarkovChain
        The estimated transition matrix and its stationary distribution.

    References
    ----------
    A. A. Markov, "An example of statistical investigation of the text Eugene
    Onegin concerning the connection of samples in chains" (1913); English
    translation in *Science in Context* 19(4), 591-600 (2006),
    doi:10.1017/S0269889706001074.

    Examples
    --------
    >>> chain = markov_chain(np.array([0, 1, 0, 0, 1]), 2)
    >>> chain.counts.tolist()
    [[1, 2], [1, 0]]
    >>> chain.transition.round(3).tolist()
    [[0.333, 0.667], [1.0, 0.0]]
    """
    _validation.integer(n_states, "n_states", 1)
    s = _validation.array(states, "states", ndim=1, kind="iu").astype(np.int64)
    if s.size and (np.min(s) < 0 or np.max(s) >= n_states):
        raise ValueError(f"states must lie in [0, {n_states})")
    pairs = s[:-1] * n_states + s[1:] if s.size > 1 else np.zeros(0, dtype=np.int64)
    counts = np.bincount(pairs, minlength=n_states**2).reshape(n_states, n_states)
    rows = counts.sum(axis=1, keepdims=True)
    P = np.where(rows > 0, counts / np.maximum(rows, 1), 1.0 / n_states)
    return MarkovChain(counts.astype(np.int64), P, stationary_distribution(P))


def generate(
    model: LanguageModel,
    length: int,
    seed: int = DEFAULT_SEED,
    prefix: IntArray | None = None,
) -> IntArray:
    """Sample ``length`` tokens from a language model, one at a time.

    Parameters
    ----------
    model
        Any :class:`~generativeaikit.ngrams.core.base.LanguageModel`; scores are
        renormalized at every step, so unnormalized models work too.
    length
        Tokens to generate.
    seed
        Random seed.
    prefix
        The starting history (its last ``order - 1`` tokens are used); missing
        positions are filled with token 0.

    Returns
    -------
    numpy.ndarray
        The ``length`` generated ids (the prefix not included).

    References
    ----------
    C. E. Shannon, "A mathematical theory of communication", *Bell System
    Technical Journal* 27(3), 379-423 (1948), doi:10.1002/j.1538-7305.1948.tb01338.x.

    Examples
    --------
    >>> from generativeaikit.ngrams import maximum_likelihood
    >>> model = maximum_likelihood(np.array([1, 2, 3, 1, 2, 3]), 4, 2)
    >>> generate(model, 5, prefix=np.array([1])).tolist()
    [2, 3, 1, 2, 3]
    """
    _validation.integer(length, "length", 0)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    k = model.order - 1
    V = model.vocab_size
    history = [0] * k + ([] if prefix is None else [int(t) for t in prefix])
    out = np.empty(length, dtype=np.int64)
    words = np.arange(V)
    for i in range(length):
        ctx = np.array(history[len(history) - k :] if k else [], dtype=np.int64)
        p = model.prob(np.repeat(ctx[None], V, 0), words)
        out[i] = rng.choice(V, p=p / p.sum())
        history.append(int(out[i]))
    return out
