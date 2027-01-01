r"""Zipf's law: the r-th most frequent word occurs about :math:`C / r^s` times."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import IntArray, ZipfFit

__all__ = ["rank_frequency", "zipf_fit"]


def rank_frequency(ids: IntArray) -> IntArray:
    """Token counts sorted in decreasing order (rank 1 first), unseen ids left out.

    Parameters
    ----------
    ids
        The token stream.

    Returns
    -------
    numpy.ndarray
        One count per distinct token; entry ``r - 1`` has rank ``r``.

    Examples
    --------
    >>> rank_frequency(np.array([2, 0, 2, 2, 0, 5])).tolist()
    [3, 2, 1]
    """
    arr = _validation.array(ids, "ids", ndim=1, kind="iu")
    counts = np.bincount(arr.astype(np.int64)) if arr.size else np.zeros(0, dtype=np.int64)
    return np.sort(counts[counts > 0])[::-1].astype(np.int64)


def zipf_fit(frequencies: IntArray, min_rank: int = 1, max_rank: int | None = None) -> ZipfFit:
    r"""Fit :math:`\log f_r = \log C - s \log r` by least squares over ranks ``min_rank..max_rank``.

    Parameters
    ----------
    frequencies
        Counts in decreasing order (see :func:`rank_frequency`).
    min_rank
        The first rank used for the fit (the extreme head and tail of real counts
        bend away from a straight line).
    max_rank
        The last rank used for the fit; the last one of all by default.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.ZipfFit
        The fitted exponent :math:`s` and constant :math:`C`, with the curve.

    References
    ----------
    G. K. Zipf, *Human Behavior and the Principle of Least Effort*,
    Addison-Wesley (1949).

    Examples
    --------
    >>> fit = zipf_fit(np.array([120, 60, 40, 30, 24]))
    >>> round(fit.exponent, 6), round(fit.constant, 6)
    (1.0, 120.0)
    """
    f = _validation.array(frequencies, "frequencies", ndim=1, kind="iu").astype(np.int64)
    _validation.integer(min_rank, "min_rank", 1)
    hi = len(f) if max_rank is None else max_rank
    _validation.integer(hi, "max_rank", min_rank + 1)
    if hi > len(f) or (f[:hi] <= 0).any() or (np.diff(f) > 0).any():
        raise ValueError("need max_rank positive frequencies in decreasing order")
    ranks = np.arange(1, len(f) + 1, dtype=np.int64)
    slope, intercept = np.polyfit(np.log(ranks[min_rank - 1 : hi]), np.log(f[min_rank - 1 : hi]), 1)
    return ZipfFit(ranks, f, float(-slope), float(np.exp(intercept)))
