"""A green-list watermark for generated text and its z-score detector (Kirchenbauer et al., 2023).

The previous token and a secret key seed a pseudo-random split of the vocabulary into a
*green list* of :math:`\\gamma |V|` tokens and a red list. Generation adds
:math:`\\delta` to green logits. Anyone with the key counts green tokens: unwatermarked
text hits the green list with probability :math:`\\gamma` per token, so the count of a
long watermarked text sits many standard deviations above :math:`\\gamma T`.
"""

from __future__ import annotations

import math

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import BoolArray, FloatArray, IntArray, WatermarkDetection
from generativeaikit.decoding.systems.generation import Processor

__all__ = [
    "detect_watermark",
    "green_list",
    "false_positive_rate",
    "watermark_processor",
]


def _check(vocab: int, gamma: float) -> int:
    _validation.integer(vocab, "vocab", minimum=2)
    _validation.probability(gamma, "gamma")
    size = round(gamma * vocab)
    if not 0 < size < vocab:
        raise ValueError("gamma * vocab must round to between 1 and vocab - 1")
    return int(size)


def green_list(prev: int, vocab: int, key: int, gamma: float = 0.5) -> BoolArray:
    """The green mask after token ``prev``: the first :math:`\\gamma |V|` ids of a keyed shuffle.

    Parameters
    ----------
    prev : int
        The previous token id, which seeds the shuffle together with ``key``.
    vocab : int
        Vocabulary size ``V``, at least 2.
    key : int
        The secret key, a non-negative integer.
    gamma : float
        Fraction of the vocabulary that is green; ``gamma * vocab`` must round to ``1`` to ``V -
        1``.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` booleans, true for the green tokens.

    Examples
    --------
    >>> int(green_list(3, 10, key=7, gamma=0.3).sum())
    3
    """
    size = _check(vocab, gamma)
    _validation.integer(prev, "prev")
    _validation.seed(key)
    mask = np.zeros(vocab, dtype=bool)
    mask[np.random.default_rng([key, prev]).permutation(vocab)[:size]] = True
    return mask


def watermark_processor(vocab: int, key: int, gamma: float = 0.5, delta: float = 2.0) -> Processor:
    """A processor adding ``delta`` to the green logits of the previous token's list.

    The previous token is the last generated one, or the last prompt token at the
    first step; the prompt must not be empty.

    Parameters
    ----------
    vocab : int
        Vocabulary size ``V``, at least 2.
    key : int
        The secret key, a non-negative integer.
    gamma : float
        Fraction of the vocabulary that is green.
    delta : float
        Bias added to the green logits, in nats, positive. Larger values mark the text more strongly
        and distort it more.

    Returns
    -------
    callable
        ``(prompt, generated, logits) -> logits``, for the ``processors`` of
        :func:`~generativeaikit.decoding.generate`.
    """
    _check(vocab, gamma)
    _validation.positive(delta, "delta")

    def process(prompt: IntArray, generated: IntArray, logits: FloatArray) -> FloatArray:
        prev = int(generated[-1]) if len(generated) else int(prompt[-1])
        out: FloatArray = logits + delta * green_list(prev, vocab, key, gamma)
        return out

    return process


def detect_watermark(
    tokens: IntArray,
    vocab: int,
    key: int,
    gamma: float = 0.5,
    threshold: float = 4.0,
    prev: int | None = None,
    unique: bool = False,
) -> WatermarkDetection:
    """The one-proportion z-test :math:`z = (|s|_G - \\gamma T) / \\sqrt{T\\gamma(1-\\gamma)}`.

    Token ``t`` is scored against the green list of token ``t - 1``; the first token is
    scored against ``prev`` (the last prompt token) if given, otherwise skipped. With
    ``unique``, each distinct ``(previous, token)`` pair is scored once, so repeated
    n-grams in low-entropy text do not inflate :math:`z` (Kirchenbauer et al., 2023,
    "On the reliability of watermarks for large language models").

    Parameters
    ----------
    tokens : numpy.ndarray
        1-D array of the token ids to test.
    vocab : int
        Vocabulary size ``V`` used when generating.
    key : int
        The secret key used when generating.
    gamma : float
        Green fraction used when generating.
    threshold : float
        The z-score above which the text is called watermarked.
    prev : int, optional
        The token before ``tokens``, to score the first one as well.
    unique : bool
        Whether to score each distinct pair only once.

    Returns
    -------
    WatermarkDetection
        The z-score with the counts it comes from; its ``detected`` property is the verdict.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> plain = rng.integers(0, 50, size=200)
    >>> detect_watermark(plain, 50, key=1).detected
    False
    """
    _check(vocab, gamma)
    _validation.array(tokens, "tokens", ndim=1, kind="iu")
    seq = tokens.tolist() if prev is None else [prev, *tokens.tolist()]
    if len(seq) < 2:
        raise ValueError("need at least one scored token")
    pairs = list(zip(seq[:-1], seq[1:], strict=True))
    if unique:
        pairs = list(dict.fromkeys(pairs))
    green = sum(bool(green_list(int(a), vocab, key, gamma)[int(b)]) for a, b in pairs)
    T = len(pairs)
    z = (green - gamma * T) / math.sqrt(T * gamma * (1 - gamma))
    return WatermarkDetection(float(z), int(green), T, float(threshold))


def false_positive_rate(threshold: float) -> float:
    """The one-sided normal tail :math:`1 - \\Phi(z)`: the large-:math:`T` false positive rate.

    Parameters
    ----------
    threshold : float
        The z-score above which a text is called watermarked.

    Returns
    -------
    float
        Probability that unwatermarked text exceeds the threshold.

    Examples
    --------
    >>> f"{false_positive_rate(4.0):.1e}"
    '3.2e-05'
    """
    return 0.5 * math.erfc(threshold / math.sqrt(2))
