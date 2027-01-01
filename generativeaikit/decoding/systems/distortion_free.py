"""Watermarks that leave the distribution of each token unchanged, and their detectors.

A green list (:mod:`generativeaikit.decoding.systems.watermark`) biases the model. These
schemes replace the sampler's randomness instead: a secret key and the last few tokens seed
the noise, so over random keys every token keeps its probability, while anyone with the key
can check that the text follows the noise. The Gumbel watermark (Aaronson, 2022) fixes the
uniforms of the Gumbel-max trick; tournament sampling, the core of SynthID-Text (Dathathri et
al., 2024), plays candidate tokens against each other on keyed random bits.

The guarantee is per token: where a context repeats, so does its noise. The detectors
therefore score each distinct context and token once.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import FloatArray, IntArray, WatermarkPValue
from generativeaikit.decoding.systems.generation import Processor
from generativeaikit.decoding.systems.sampling import temperature_scale
from generativeaikit.decoding.utils import chi2_sf, log_softmax

__all__ = [
    "detect_gumbel_watermark",
    "detect_tournament_watermark",
    "gumbel_watermark_processor",
    "tournament_probs",
    "tournament_processor",
]


def _check(vocab: int, key: int, context: int) -> None:
    _validation.integer(vocab, "vocab", minimum=2)
    _validation.seed(key)
    _validation.integer(context, "context", minimum=1)


def _rng(key: int, context: IntArray) -> np.random.Generator:
    return np.random.default_rng([key, len(context), *context.tolist()])


def _uniforms(vocab: int, key: int, context: IntArray) -> FloatArray:
    """One keyed uniform per token, strictly between 0 and 1."""
    draws = _rng(key, context).random(vocab)
    out: FloatArray = np.maximum(draws, np.finfo(np.float64).tiny)
    return out


def _windows(tokens: IntArray, context: int) -> Iterator[IntArray]:
    """Each distinct run of ``context`` tokens and the token after it."""
    _validation.array(tokens, "tokens", ndim=1, kind="iu")
    if len(tokens) <= context:
        raise ValueError("need more tokens than the context length")
    runs = [tuple(tokens[i : i + context + 1].tolist()) for i in range(len(tokens) - context)]
    for run in dict.fromkeys(runs):
        yield np.array(run, dtype=np.int64)


def gumbel_watermark_processor(
    vocab: int, key: int, context: int = 4, temperature: float = 1.0
) -> Processor:
    """Gumbel-max sampling with keyed noise (Aaronson, 2022).

    The last ``context`` tokens and ``key`` give one uniform :math:`r_x` per token, and the
    processor keeps only

    .. math::

       x^* = \\arg\\max_x r_x^{1 / p(x)} = \\arg\\max_x \\big[\\ell_x - \\log(-\\log r_x)\\big],

    a draw from :math:`p = \\operatorname{softmax}(\\ell)` by the Gumbel-max trick. Given the key
    the text is deterministic.

    Parameters
    ----------
    vocab : int
        Vocabulary size ``V``, at least 2.
    key : int
        The secret key, a non-negative integer.
    context : int
        Number of previous tokens that seed the noise, at least 1. Longer ones repeat less often;
        shorter ones survive more edits.
    temperature : float
        Divisor of the logits, at least 0. Set it here: the one in
        :func:`~generativeaikit.decoding.generate` comes too late to have an effect.

    Returns
    -------
    callable
        ``(prompt, generated, logits) -> logits``, for the ``processors`` of
        :func:`~generativeaikit.decoding.generate`; all but the chosen token get ``-inf``.
    """
    _check(vocab, key, context)

    def process(prompt: IntArray, generated: IntArray, logits: FloatArray) -> FloatArray:
        last = np.concatenate([prompt, generated])[-context:]
        noise = -np.log(-np.log(_uniforms(vocab, key, last)))
        return temperature_scale(temperature_scale(logits, temperature) + noise, 0.0)

    return process


def detect_gumbel_watermark(
    tokens: IntArray, vocab: int, key: int, context: int = 4
) -> WatermarkPValue:
    """The exact test for :func:`gumbel_watermark_processor`.

    The score is :math:`S = -\\sum_t \\log(1 - r_{x_t})`. Without the key each :math:`r_{x_t}` is
    uniform, so :math:`S` is a sum of :math:`T` unit exponentials and :math:`2S` follows
    :math:`\\chi^2_{2T}`. The watermark picks tokens whose :math:`r` is close to 1.

    Parameters
    ----------
    tokens : numpy.ndarray
        1-D array of the token ids to test, longer than ``context``.
    vocab : int
        Vocabulary size ``V`` used when generating.
    key : int
        The secret key used when generating.
    context : int
        Context length used when generating. The first ``context`` tokens are not scored.

    Returns
    -------
    WatermarkPValue
        The score, its p-value and the number of scored tokens.

    Examples
    --------
    >>> plain = np.random.default_rng(0).integers(0, 50, size=200)
    >>> detect_gumbel_watermark(plain, 50, key=1).p_value > 0.01
    True
    """
    _check(vocab, key, context)
    terms = [-math.log1p(-_uniforms(vocab, key, w[:-1])[w[-1]]) for w in _windows(tokens, context)]
    score = math.fsum(terms)
    return WatermarkPValue(score, chi2_sf(2 * score, 2 * len(terms)), len(terms))


def tournament_probs(probs: FloatArray, bits: IntArray) -> FloatArray:
    """The winner's distribution in a knockout tournament on random bits (Dathathri et al., 2024).

    In each layer two independent candidates meet, the one with the larger bit wins and ties are
    settled by a coin, so for a layer with bits :math:`g`

    .. math::

       p'(x) = p(x)\\, \\Big[1 + g(x) - \\sum_y g(y)\\, p(y)\\Big],

    applied once per layer. This is the limit law of a tournament between :math:`2^m` samples.
    Averaged over fair random bits :math:`p'` equals :math:`p`.

    Parameters
    ----------
    probs : numpy.ndarray
        ``(V,)`` probabilities of the candidates.
    bits : numpy.ndarray
        ``(m, V)`` bits, 0 or 1, one row per layer.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` probabilities of the winner.

    Examples
    --------
    >>> tournament_probs(np.array([0.5, 0.5]), np.array([[1, 0]])).tolist()
    [0.75, 0.25]
    """
    _validation.array(probs, "probs", ndim=1)
    _validation.array(bits, "bits", ndim=2, kind="iu")
    p = probs.astype(np.float64)
    for g in bits:
        p = p * np.maximum(1 + g - g @ p, 0.0)  # rounding can leave -1e-16
        p /= p.sum()
    return p


def _bits(vocab: int, key: int, layers: int, context: IntArray) -> IntArray:
    out: IntArray = _rng(key, context).integers(0, 2, size=(layers, vocab))
    return out


def tournament_processor(vocab: int, key: int, layers: int = 30, context: int = 4) -> Processor:
    """Tournament sampling with keyed bits, as in SynthID-Text (Dathathri et al., 2024).

    Replaces the logits by the log of :func:`tournament_probs`; the sampler then draws the
    winner with its own randomness. Keep ``temperature=1`` and no truncation in
    :func:`~generativeaikit.decoding.generate`, which would act after the watermark.

    Parameters
    ----------
    vocab : int
        Vocabulary size ``V``, at least 2.
    key : int
        The secret key, a non-negative integer.
    layers : int
        Number of tournament layers ``m``, at least 1; the published system uses 30.
    context : int
        Number of previous tokens that seed the bits, at least 1.

    Returns
    -------
    callable
        ``(prompt, generated, logits) -> logits``, for the ``processors`` of
        :func:`~generativeaikit.decoding.generate`.
    """
    _check(vocab, key, context)
    _validation.integer(layers, "layers", minimum=1)

    def process(prompt: IntArray, generated: IntArray, logits: FloatArray) -> FloatArray:
        last = np.concatenate([prompt, generated])[-context:]
        p = tournament_probs(np.exp(log_softmax(logits)), _bits(vocab, key, layers, last))
        with np.errstate(divide="ignore"):
            out: FloatArray = np.log(p)
        return out

    return process


def detect_tournament_watermark(
    tokens: IntArray, vocab: int, key: int, layers: int = 30, context: int = 4
) -> WatermarkPValue:
    """The mean-score test for :func:`tournament_processor`.

    Without the key the :math:`Tm` bits of the chosen tokens are fair coins, so their sum
    :math:`G` gives :math:`z = (2G - Tm) / \\sqrt{Tm}`, close to standard normal. The watermark
    favours ones.

    Parameters
    ----------
    tokens : numpy.ndarray
        1-D array of the token ids to test, longer than ``context``.
    vocab : int
        Vocabulary size ``V`` used when generating.
    key : int
        The secret key used when generating.
    layers : int
        Number of layers used when generating.
    context : int
        Context length used when generating. The first ``context`` tokens are not scored.

    Returns
    -------
    WatermarkPValue
        The z-score, its one-sided normal p-value and the number of scored tokens.

    Examples
    --------
    >>> plain = np.random.default_rng(0).integers(0, 50, size=200)
    >>> detect_tournament_watermark(plain, 50, key=1).p_value > 0.01
    True
    """
    _check(vocab, key, context)
    _validation.integer(layers, "layers", minimum=1)
    ones = [
        int(_bits(vocab, key, layers, w[:-1])[:, w[-1]].sum()) for w in _windows(tokens, context)
    ]
    n = len(ones) * layers
    z = (2 * sum(ones) - n) / math.sqrt(n)
    return WatermarkPValue(z, 0.5 * math.erfc(z / math.sqrt(2)), len(ones))
