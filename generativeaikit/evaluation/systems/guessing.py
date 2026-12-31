"""Shannon's guessing game: bounds on the entropy of text from guess counts.

C. E. Shannon, "Prediction and entropy of printed English", *Bell System Technical
Journal* 30, 50 (1951).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import CharNGramModel, GuessingBounds
from generativeaikit.evaluation.systems.perplexity import _codes, _encode, _lookup

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:
    FloatArray = IntArray = np.ndarray

__all__ = [
    "guess_ranks",
    "guessing_bounds",
    "text_from_ranks",
]


def _next_probs(model: CharNGramModel, ids: IntArray, positions: IntArray) -> FloatArray:
    """``(m, vocab)`` probabilities of every character at each position of ``ids``."""
    size = len(model.vocab)
    V = max(size, 2)
    p = np.full((len(positions), size), 1.0 / size)
    for n in range(1, model.order + 1):
        ok = positions >= n - 1
        context = _codes(ids, positions[ok], n, V) // V
        joint = context[:, None] * V + np.arange(size)
        c_hw = _lookup(model.joint_keys[n - 1], model.joint_counts[n - 1], joint)
        c_h = _lookup(model.context_keys[n - 1], model.context_counts[n - 1], context)[:, None]
        t_h = _lookup(model.context_keys[n - 1], model.context_types[n - 1], context)[:, None]
        denom = np.where(c_h > 0, c_h + t_h, 1)
        p[ok] = np.where(c_h > 0, (c_hw + t_h * p[ok]) / denom, p[ok])
    return p


def _guess_order(probs: FloatArray) -> IntArray:
    """Characters from most to least likely; ties go to the earlier one."""
    return np.argsort(-probs, axis=-1, kind="stable")


def guess_ranks(model: CharNGramModel, text: str) -> IntArray:
    """Number of guesses the model needs for each character of ``text``.

    Before each character the model sees everything to its left and guesses characters
    from the most to the least likely until it is right. Rank 1 is a correct first
    guess. The model stands in for Shannon's human subjects.

    Parameters
    ----------
    model : CharNGramModel
        Fitted character model from :func:`fit_char_ngram`.
    text : str
        Characters to guess. Each must be in the vocabulary of the model.

    Returns
    -------
    numpy.ndarray of int
        ``(len(text),)`` guess counts, from 1 to the vocabulary size.

    Examples
    --------
    >>> from generativeaikit.evaluation import fit_char_ngram
    >>> guess_ranks(fit_char_ngram("abababab", order=2), "abab")
    array([1, 1, 1, 1])
    """
    ids = _encode(model.vocab, text)
    order = _guess_order(_next_probs(model, ids, np.arange(len(ids))))
    return np.asarray((order == ids[:, None]).argmax(1) + 1, dtype=np.int64)


def text_from_ranks(model: CharNGramModel, ranks: IntArray) -> str:
    """Recover the text from its guess counts, using an identical guesser.

    This is why the counts bound the entropy of the text: they lose nothing. Shannon
    called them the reduced text.

    Parameters
    ----------
    model : CharNGramModel
        The model that produced the counts.
    ranks : numpy.ndarray of int
        ``(n,)`` guess counts from :func:`guess_ranks`.

    Returns
    -------
    str
        The original text, ``n`` characters.

    Examples
    --------
    >>> from generativeaikit.evaluation import fit_char_ngram
    >>> model = fit_char_ngram("hello world", order=3)
    >>> text_from_ranks(model, guess_ranks(model, "hold her"))
    'hold her'
    """
    v.array(ranks, "ranks", ndim=1, kind="iu")
    if np.any((ranks < 1) | (ranks > len(model.vocab))):
        raise ValueError("ranks must lie between 1 and the vocabulary size")
    ids = np.zeros(len(ranks), dtype=np.int64)
    for i, rank in enumerate(ranks):
        ids[i] = _guess_order(_next_probs(model, ids, np.array([i])))[0, rank - 1]
    return "".join(model.vocab[i] for i in ids)


def guessing_bounds(ranks: IntArray, vocab_size: int) -> GuessingBounds:
    """Shannon's bounds on the entropy per character.

    With :math:`q_i` the fraction of characters that took :math:`i` guesses,

    .. math::

       \\sum_i i\\,(q_i - q_{i+1}) \\log_2 i \\;\\le\\; H \\;\\le\\; -\\sum_i q_i \\log_2 q_i.

    The upper bound holds for any fixed guesser, because the counts determine the text.
    The lower bound assumes an *ideal* guesser, one that knows the true probabilities;
    for a model or a person it is only an estimate. Both treat the measured fractions
    as exact, so the text must be long. The fractions are sorted into decreasing order
    for the lower bound, as an ideal guesser would give them.

    Parameters
    ----------
    ranks : numpy.ndarray of int
        ``(n,)`` guess counts from :func:`guess_ranks`.
    vocab_size : int
        Number of characters that could be guessed.

    Returns
    -------
    GuessingBounds
        Both bounds, in bits per character, and the fractions.

    Examples
    --------
    >>> bounds = guessing_bounds(np.array([1, 2, 1, 2]), vocab_size=2)
    >>> bounds.lower, bounds.upper
    (1.0, 1.0)
    """
    v.array(ranks, "ranks", ndim=1, kind="iu")
    v.integer(vocab_size, "vocab_size", 1)
    if len(ranks) == 0 or np.any((ranks < 1) | (ranks > vocab_size)):
        raise ValueError("ranks must be non-empty and lie between 1 and vocab_size")
    q = np.bincount(ranks, minlength=vocab_size + 1)[1:] / len(ranks)
    ideal, i = np.sort(q)[::-1], np.arange(1, vocab_size + 1)
    lower = float((i * (ideal - np.append(ideal[1:], 0.0)) * np.log2(i)).sum())
    used = q[q > 0]
    return GuessingBounds(lower, float(-(used * np.log2(used)).sum()) + 0.0, q)
