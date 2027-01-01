r"""The noisy channel (Jelinek, 1976): a language model as the prior of a decoder.

A message :math:`w` is sent and a garbled :math:`x` is received. The best guess
maximizes :math:`P(w)\,P(x \mid w)`: the language model times the channel. In
speech recognition the channel is a speaker and a microphone; here it is a typist
who hits wrong letters, which needs no acoustic model.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.ngrams.core.base import FloatArray, IntArray, LanguageModel

__all__ = ["garble", "noisy_channel_decode", "spelling_candidates"]

_ALPHABET = 26


def garble(words: Sequence[str], error_rate: float, seed: int = DEFAULT_SEED) -> list[str]:
    """Replace each letter, with probability ``error_rate``, by a different random letter.

    Parameters
    ----------
    words
        The words sent. Characters other than ``a``-``z`` pass unchanged.
    error_rate
        The chance that a letter is replaced.
    seed
        Seed of the random errors.

    Returns
    -------
    list of str
        The words received, each as long as the word sent.

    Examples
    --------
    >>> garble(["to", "be", "!"], 0.0)
    ['to', 'be', '!']
    """
    _validation.probability(error_rate, "error_rate")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    out = []
    for word in words:
        letters = list(word)
        for i, ch in enumerate(letters):
            if "a" <= ch <= "z" and rng.random() < error_rate:
                shift = int(rng.integers(1, _ALPHABET))
                letters[i] = chr((ord(ch) - ord("a") + shift) % _ALPHABET + ord("a"))
        out.append("".join(letters))
    return out


def spelling_candidates(
    received: str, tokens: Sequence[str], error_rate: float, max_candidates: int = 50
) -> tuple[IntArray, FloatArray]:
    r"""The vocabulary words most likely to have been garbled into ``received``.

    With :math:`d` letters different out of :math:`m`, the channel of
    :func:`garble` gives

    .. math::

       \ln P(x \mid w) = d \ln \frac{\varepsilon}{25} + (m - d) \ln (1 - \varepsilon).

    Parameters
    ----------
    received
        The word received.
    tokens
        The vocabulary; a word's id is its position.
    error_rate
        The channel's :math:`\varepsilon`, strictly between 0 and 1.
    max_candidates
        How many words to keep, nearest first and by id among equals.

    Returns
    -------
    ids : numpy.ndarray
        The ids of the candidates, all as long as ``received``. If the
        vocabulary has no word of that length, the single id 0.
    log_likelihoods : numpy.ndarray
        :math:`\ln P(x \mid w)` of each (0 for the stand-in id 0).

    Raises
    ------
    ValueError
        ``error_rate`` is not strictly between 0 and 1.

    Examples
    --------
    >>> ids, ll = spelling_candidates("tp", ["<unk>", "be", "to"], 0.1)
    >>> ids.tolist(), ll.round(2).tolist()
    ([2, 1], [-5.63, -11.04])
    """
    _validation.probability(error_rate, "error_rate")
    if not 0 < error_rate < 1:
        raise ValueError("error_rate must be strictly between 0 and 1")
    _validation.integer(max_candidates, "max_candidates", 1)
    ids = np.array([i for i, t in enumerate(tokens) if len(t) == len(received)], dtype=np.int64)
    if ids.size == 0:
        return np.zeros(1, dtype=np.int64), np.zeros(1)
    d = np.array([sum(a != b for a, b in zip(tokens[int(i)], received, strict=True)) for i in ids])
    keep = np.argsort(d, kind="stable")[:max_candidates]
    ll = d * np.log(error_rate / (_ALPHABET - 1)) + (len(received) - d) * np.log1p(-error_rate)
    return ids[keep], np.asarray(ll[keep], dtype=np.float64)


def noisy_channel_decode(
    candidates: Sequence[tuple[IntArray, FloatArray]],
    model: LanguageModel,
    lm_weight: float = 1.0,
    start: int = 0,
) -> IntArray:
    r"""The most probable message: :math:`\arg\max_w P(w)^\alpha \prod_t P(x_t \mid w_t)`.

    Dynamic programming (Viterbi's algorithm) finds the exact maximum over all
    combinations of candidates, in time proportional to the message length.

    Parameters
    ----------
    candidates
        For each position, the candidate ids and their channel
        log-likelihoods :math:`\ln P(x_t \mid w)`, as from
        :func:`spelling_candidates`.
    model
        A unigram or bigram :class:`~generativeaikit.ngrams.core.base.LanguageModel`.
    lm_weight
        The exponent :math:`\alpha`; 0 ignores the language model.
    start
        The token id taken to precede the message.

    Returns
    -------
    numpy.ndarray
        One token id per position.

    Raises
    ------
    ValueError
        ``model`` has order above 2, or ``lm_weight`` is negative.

    References
    ----------
    F. Jelinek, "Continuous speech recognition by statistical methods",
    *Proceedings of the IEEE* 64(4), 532-556 (1976).

    Examples
    --------
    >>> from generativeaikit.ngrams.systems.smoothing import witten_bell
    >>> bigram = witten_bell(np.array([0, 1, 2, 0, 1, 2]), 4, 2)
    >>> tie = np.array([2, 3]), np.zeros(2)
    >>> noisy_channel_decode([(np.array([1]), np.zeros(1)), tie], bigram).tolist()
    [1, 2]
    """
    if model.order > 2:
        raise ValueError("model must be a unigram or bigram model")
    if lm_weight < 0:
        raise ValueError("lm_weight must be non-negative")
    previous = np.array([start], dtype=np.int64)
    score: FloatArray = np.zeros(1)
    back = []
    for ids, log_likelihood in candidates:
        contexts = np.repeat(previous, len(ids))[:, None][:, : model.order - 1]
        p = model.prob(contexts, np.tile(ids, len(previous)))
        total = score[:, None] + lm_weight * np.log(p).reshape(len(previous), len(ids))
        best = np.argmax(total, axis=0)
        back.append(best)
        score = total[best, np.arange(len(ids))] + log_likelihood
        previous = ids
    out = np.empty(len(candidates), dtype=np.int64)
    j = int(np.argmax(score))
    for t in range(len(candidates) - 1, -1, -1):
        out[t] = candidates[t][0][j]
        j = int(back[t][j])
    return out
