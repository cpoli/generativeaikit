"""Denoising from the score alone: Robbins' empirical Bayes and Tweedie's formula.

The best guess of a clean value given a noisy one, the posterior mean, depends on the unknown
prior only through the distribution of the *noisy* values.

References
----------
Robbins, H. (1956). An empirical Bayes approach to statistics. Proceedings of the Third
Berkeley Symposium on Mathematical Statistics and Probability, 1, 157-163.
Efron, B. (2011). Tweedie's formula and selection bias. Journal of the American Statistical
Association, 106(496), 1602-1614. doi:10.1198/jasa.2011.tm11181.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray, IntArray

__all__ = ["robbins_estimate", "tweedie"]


def robbins_estimate(counts: IntArray) -> FloatArray:
    """Robbins' estimate ``(k + 1) N_{k+1} / N_k`` of the Poisson mean behind each count.

    ``E[lambda | k] = (k + 1) p(k + 1) / p(k)`` for any prior on ``lambda``; ``N_k``, the
    number of observations equal to ``k``, stands in for ``p(k)``.

    Parameters
    ----------
    counts : ndarray
        One Poisson count per unit, non-negative integers, shape ``(n,)``.

    Returns
    -------
    ndarray
        Estimated mean of each unit, shape ``(n,)``. It is noisy where few units share a count.

    Examples
    --------
    >>> robbins_estimate(np.array([0, 0, 0, 0, 1, 1, 2])).tolist()
    [0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 0.0]
    """
    k: IntArray = np.asarray(counts, dtype=np.int64)
    n = np.bincount(k, minlength=int(np.max(k)) + 2)
    out: FloatArray = (k + 1) * n[k + 1] / n[k]
    return out


def tweedie(x: FloatArray, score: FloatArray, alpha: float, sigma: float) -> FloatArray:
    """Tweedie's formula ``E[x_0 | x] = (x + sigma^2 grad log p(x)) / alpha``.

    Parameters
    ----------
    x : ndarray
        Noisy data ``alpha x_0 + sigma eps``, shape ``(n, d)``.
    score : ndarray
        Score of the noisy density at `x`, shape ``(n, d)``.
    alpha : float
        Signal scale, positive; 1 when noise is only added.
    sigma : float
        Noise standard deviation.

    Returns
    -------
    ndarray
        Posterior mean of the clean data, shape ``(n, d)``.

    Examples
    --------
    A standard normal seen through unit noise has the noisy score ``-x / 2``, so the best
    guess halves the observation:

    >>> x = np.array([[2.0, -4.0]])
    >>> tweedie(x, -x / 2, 1.0, 1.0).tolist()
    [[1.0, -2.0]]
    """
    out: FloatArray = (x + sigma**2 * score) / alpha
    return out
