r"""Prediction by partial matching (Cleary and Witten, 1984): n-grams as a compressor.

PPM learns while it codes. Each symbol is predicted from the counts of the text
before it, starting at the longest context; if the symbol is new there, the coder
sends an *escape* and tries a shorter context. How likely an escape should be is
the zero-frequency problem, and its answer became Witten-Bell smoothing
(:func:`~generativeaikit.ngrams.systems.smoothing.witten_bell`).
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import FloatArray, IntArray

__all__ = ["ppm_code_lengths"]


def ppm_code_lengths(ids: IntArray, vocab_size: int, order: int, escape: str = "C") -> FloatArray:
    r"""Bits an adaptive PPM model of the given order needs for each symbol.

    In a context with :math:`n` counted symbols of :math:`t` distinct kinds, a
    symbol seen :math:`c` times and the escape get

    .. math::

       \text{method A: } \frac{c}{n + 1},\ \frac{1}{n + 1};
       \qquad
       \text{method C: } \frac{c}{n + t},\ \frac{t}{n + t}.

    Symbols already ruled out by an escape from a longer context are excluded
    from the counts of the shorter ones. Below the unigrams, the symbols not yet
    excluded are equally likely. An arithmetic coder reaches the sum of these
    lengths to within about two bits.

    Parameters
    ----------
    ids
        The text as symbol ids, each in ``[0, vocab_size)``.
    vocab_size
        The alphabet size.
    order
        The model's n: the longest context has ``order - 1`` symbols.
    escape
        ``"A"`` (Cleary and Witten, 1984) or ``"C"`` (Moffat, 1990).

    Returns
    -------
    numpy.ndarray
        :math:`-\log_2 P` of every symbol given those before it, shape
        ``(len(ids),)``. Nothing is trained in advance, so the first symbol
        costs :math:`\log_2` of the alphabet size.

    Raises
    ------
    ValueError
        ``escape`` is not ``"A"`` or ``"C"``, or an id is out of range.

    References
    ----------
    J. G. Cleary and I. H. Witten, "Data compression using adaptive coding and
    partial string matching", *IEEE Transactions on Communications* 32(4),
    396-402 (1984). A. Moffat, "Implementing the PPM data compression scheme",
    *IEEE Transactions on Communications* 38(11), 1917-1921 (1990).

    Examples
    --------
    >>> ppm_code_lengths(np.array([0, 0, 0, 1]), 2, 1).round(3).tolist()
    [1.0, 1.0, 0.585, 2.0]
    """
    _validation.integer(vocab_size, "vocab_size", 1)
    _validation.integer(order, "order", 1)
    if escape not in ("A", "C"):
        raise ValueError("escape must be 'A' or 'C'")
    arr = _validation.array(ids, "ids", ndim=1, kind="iu")
    if arr.size and (arr.min() < 0 or arr.max() >= vocab_size):
        raise ValueError("ids must lie in [0, vocab_size)")
    text = tuple(arr.tolist())
    tables: list[dict[tuple[int, ...], dict[int, int]]] = [{} for _ in range(order)]
    probs = np.empty(len(text))
    for i, symbol in enumerate(text):
        p = 1.0
        excluded: set[int] = set()
        for k in range(min(order - 1, i), -1, -1):
            counts = tables[k].get(text[i - k : i])
            if counts is None:
                continue
            n = t = 0
            for s, c in counts.items():
                if s not in excluded:
                    n += c
                    t += 1
            if t == 0:  # every symbol here is already ruled out: no escape is sent
                continue
            esc = 1 if escape == "A" else t
            if symbol in counts:
                p *= counts[symbol] / (n + esc)
                break
            p *= esc / (n + esc)
            excluded.update(counts)
        else:
            p /= vocab_size - len(excluded)
        probs[i] = p
        for k in range(min(order - 1, i) + 1):
            counts = tables[k].setdefault(text[i - k : i], {})
            counts[symbol] = counts.get(symbol, 0) + 1
    return np.asarray(-np.log2(probs), dtype=np.float64)
