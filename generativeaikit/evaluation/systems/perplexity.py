"""Perplexity under an interpolated Witten-Bell character n-gram model.

F. Jelinek, R. L. Mercer, L. R. Bahl and J. K. Baker, "Perplexity -- a measure of
the difficulty of speech recognition tasks", *J. Acoust. Soc. Am.* 62(S1), S63
(1977). Smoothing: I. H. Witten and T. C. Bell, "The zero-frequency problem",
*IEEE Trans. Inf. Theory* 37(4), 1085-1094 (1991). :mod:`generativeaikit.ngrams` teaches the
smoothing family in full; this model is the domain's own small scorer.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import CharNGramModel

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:
    FloatArray = IntArray = np.ndarray

__all__ = [
    "bits_per_character",
    "char_log_probs",
    "conditional_distribution",
    "fit_char_ngram",
    "perplexity",
]


def _encode(vocab: str, text: str) -> IntArray:
    table = {c: i for i, c in enumerate(vocab)}
    try:
        return np.fromiter((table[c] for c in text), dtype=np.int64, count=len(text))
    except KeyError as err:
        raise ValueError(f"character {err.args[0]!r} is not in the model vocabulary") from None


def _codes(ids: IntArray, positions: IntArray, n: int, V: int) -> IntArray:
    """Pack ``ids[p - n + 1 : p + 1]`` into one base-``V`` integer per position."""
    code = np.zeros(len(positions), dtype=np.int64)
    for j in range(n - 1, -1, -1):
        code = code * V + ids[positions - j]
    return code


def fit_char_ngram(text: str, order: int, vocab: str | None = None) -> CharNGramModel:
    """Count every n-gram of ``text`` up to ``order`` characters.

    Parameters
    ----------
    text
        Training text.
    order
        Longest n-gram, at least 1.
    vocab
        The characters the model may score; defaults to the characters of ``text``.

    Returns
    -------
    CharNGramModel
        Sorted count tables per order.

    Examples
    --------
    >>> model = fit_char_ngram("abab", order=2)
    >>> model.vocab, model.joint_counts[1].tolist()
    ('ab', [2, 1])
    """
    v.integer(order, "order", 1)
    vocab = "".join(sorted(set(text if vocab is None else vocab)))
    V = max(len(vocab), 2)
    if order * math.log(V) > 62 * math.log(2):
        raise ValueError("order too high to pack the n-grams into int64")
    ids = _encode(vocab, text)
    jk, jc, ck, cc, ct = [], [], [], [], []
    for n in range(1, order + 1):
        joint = _codes(ids, np.arange(n - 1, len(ids)), n, V)
        keys, counts = np.unique(joint, return_counts=True)
        ctx, start, types = np.unique(keys // V, return_index=True, return_counts=True)
        jk.append(keys)
        jc.append(counts.astype(np.int64))
        ck.append(ctx)
        cc.append(np.add.reduceat(counts, start).astype(np.int64) if len(keys) else counts)
        ct.append(types.astype(np.int64))
    return CharNGramModel(order, vocab, tuple(jk), tuple(jc), tuple(ck), tuple(cc), tuple(ct))


def _lookup(keys: IntArray, values: IntArray, query: IntArray) -> IntArray:
    if len(keys) == 0:
        return np.zeros(len(query), dtype=np.int64)
    idx = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
    return np.where(keys[idx] == query, values[idx], 0)


def _probs(model: CharNGramModel, ids: IntArray, positions: IntArray) -> FloatArray:
    V = max(len(model.vocab), 2)
    p = np.full(len(positions), 1.0 / len(model.vocab))
    for n in range(1, model.order + 1):
        ok = positions >= n - 1
        pos = positions[ok]
        joint = _codes(ids, pos, n, V)
        c_hw = _lookup(model.joint_keys[n - 1], model.joint_counts[n - 1], joint)
        c_h = _lookup(model.context_keys[n - 1], model.context_counts[n - 1], joint // V)
        t_h = _lookup(model.context_keys[n - 1], model.context_types[n - 1], joint // V)
        lower = p[ok]
        denom = np.where(c_h > 0, c_h + t_h, 1)
        p[ok] = np.where(c_h > 0, (c_hw + t_h * lower) / denom, lower)
    return p


def char_log_probs(model: CharNGramModel, text: str, context: str = "") -> FloatArray:
    """Natural-log probability of each character of ``text`` given what precedes it.

    Witten-Bell interpolation backs off from order :math:`n` to :math:`n - 1`:

    .. math::

       P_n(w \\mid h) = \\frac{c(hw) + T(h)\\, P_{n-1}(w \\mid h')}{c(h) + T(h)},

    with :math:`T(h)` the number of distinct characters seen after :math:`h`,
    :math:`h'` the history without its oldest character and :math:`P_0` uniform. An
    unseen history uses :math:`P_{n-1}` unchanged. ``context`` supplies history
    before the first scored character but is not scored itself.

    Parameters
    ----------
    model : CharNGramModel
        Fitted character model from :func:`fit_char_ngram`.
    text : str
        Characters to score. Each must be in the vocabulary of the model.
    context : str, optional
        Text that comes before ``text``; empty by default.

    Returns
    -------
    numpy.ndarray
        ``(len(text),)`` natural-log probabilities.

    Examples
    --------
    >>> model = fit_char_ngram("abababab", order=2)
    >>> bool(np.exp(char_log_probs(model, "b", context="a"))[0] > 0.85)
    True
    """
    full = _encode(model.vocab, context + text)
    positions = np.arange(len(context), len(full))
    return np.log(_probs(model, full, positions))


def conditional_distribution(model: CharNGramModel, history: str) -> FloatArray:
    """:math:`P(w \\mid \\text{history})` for every character ``w`` of the vocabulary.

    Parameters
    ----------
    model : CharNGramModel
        Fitted character model from :func:`fit_char_ngram`.
    history : str
        Preceding text; the model uses its last ``order - 1`` characters.

    Returns
    -------
    numpy.ndarray
        ``(vocab,)`` probabilities in the order of ``model.vocab``, summing to 1.

    Examples
    --------
    >>> model = fit_char_ngram("hello world", order=3)
    >>> bool(abs(conditional_distribution(model, "he").sum() - 1) < 1e-12)
    True
    """
    base = _encode(model.vocab, history)
    ids = np.concatenate(
        [np.repeat(base[None], len(model.vocab), 0), np.arange(len(model.vocab))[:, None]], axis=1
    )
    out = np.empty(len(model.vocab))
    for w in range(len(model.vocab)):
        out[w] = _probs(model, ids[w], np.array([len(base)]))[0]
    return out


def perplexity(log_probs: FloatArray) -> float:
    """:math:`\\exp(-\\frac{1}{N}\\sum_i \\log p_i)`: the effective branching factor.

    Parameters
    ----------
    log_probs : numpy.ndarray
        ``(n,)`` natural-log probabilities, one per character.

    Returns
    -------
    float
        The perplexity, at least 1.

    Examples
    --------
    >>> perplexity(np.log(np.full(10, 0.25)))
    4.0
    """
    v.array(log_probs, "log_probs", ndim=1, kind="f")
    if len(log_probs) == 0:
        raise ValueError("log_probs is empty")
    return float(np.exp(-log_probs.mean()))


def bits_per_character(log_probs: FloatArray) -> float:
    """Cross-entropy in bits: :math:`\\log_2` of the perplexity.

    Parameters
    ----------
    log_probs : numpy.ndarray
        ``(n,)`` natural-log probabilities, one per character.

    Returns
    -------
    float
        Bits per character, at least 0.

    Examples
    --------
    >>> bits_per_character(np.log(np.full(4, 0.5)))
    1.0
    """
    return float(np.log2(perplexity(log_probs)))
