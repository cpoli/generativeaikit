"""pass@k for code generation: the unbiased estimator of Chen et al.

M. Chen et al., "Evaluating large language models trained on code",
arXiv:2107.03374 (2021).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import PassAtKStudy

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray

__all__ = ["naive_pass_at_k", "pass_at_k", "pass_at_k_enumerated", "simulate_pass_at_k"]


def _check(n: int, c: int, k: int) -> None:
    v.integer(n, "n", 1)
    v.integer(c, "c", 0)
    v.integer(k, "k", 1)
    if c > n or k > n:
        raise ValueError("need c <= n and k <= n")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from ``c`` correct out of ``n`` samples.

    .. math::

       1 - \\binom{n-c}{k} \\Big/ \\binom{n}{k}
       = 1 - \\prod_{i=n-c+1}^{n} \\Bigl(1 - \\frac{k}{i}\\Bigr),

    the probability that a random size-``k`` subset of the samples has a correct
    one. The product form avoids huge binomials.

    Parameters
    ----------
    n : int
        Number of samples drawn for the problem.
    c : int
        How many of them are correct, from 0 to ``n``.
    k : int
        Number of attempts allowed, from 1 to ``n``.

    Returns
    -------
    float
        The estimated probability; 1 when fewer than ``k`` samples are wrong.

    Examples
    --------
    >>> pass_at_k(10, 1, 3)  # doctest: +ELLIPSIS
    0.3...
    """
    _check(n, c, k)
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_at_k_enumerated(n: int, c: int, k: int) -> float:
    """Brute force: the fraction of all ``k``-subsets that contain a correct sample.

    Parameters
    ----------
    n : int
        Number of samples drawn for the problem, at most 20.
    c : int
        How many of them are correct, from 0 to ``n``.
    k : int
        Number of attempts allowed, from 1 to ``n``.

    Returns
    -------
    float
        The same value as :func:`pass_at_k`.
    """
    _check(n, c, k)
    if n > 20:
        raise ValueError("enumeration is limited to n <= 20")
    subsets = list(itertools.combinations(range(n), k))
    return sum(min(s) < c for s in subsets) / len(subsets)


def naive_pass_at_k(n: int, c: int, k: int) -> float:
    """The plug-in :math:`1 - (1 - c/n)^k`, which is biased low for ``k > 1``.

    Parameters
    ----------
    n : int
        Number of samples drawn for the problem.
    c : int
        How many of them are correct, from 0 to ``n``.
    k : int
        Number of attempts allowed, from 1 to ``n``.

    Returns
    -------
    float
        The biased estimate.
    """
    _check(n, c, k)
    return float(1 - (1 - c / n) ** k)


def simulate_pass_at_k(
    success_probs: FloatArray, n: int, ks: Sequence[int], seed: int
) -> PassAtKStudy:
    """Draw ``n`` samples per problem and average each estimator over problems.

    Parameters
    ----------
    success_probs : numpy.ndarray
        ``(problems,)`` chance that one sample solves each problem.
    n : int
        Number of samples drawn per problem.
    ks : sequence of int
        Values of ``k`` to evaluate, each at most ``n``.
    seed : int
        Seed of the random generator.

    Returns
    -------
    PassAtKStudy
        True, unbiased and naive pass@k, each ``(len(ks),)``.
    """
    v.array(success_probs, "success_probs", ndim=1, kind="f")
    v.seed(seed)
    rng = np.random.default_rng(seed)
    c = rng.binomial(n, success_probs)
    k_arr = np.asarray(ks, dtype=np.int64)
    true = np.array([np.mean(1 - (1 - success_probs) ** k) for k in k_arr])
    unbiased = np.array([np.mean([pass_at_k(n, int(ci), int(k)) for ci in c]) for k in k_arr])
    naive = np.array([np.mean([naive_pass_at_k(n, int(ci), int(k)) for ci in c]) for k in k_arr])
    return PassAtKStudy(k_arr, true, unbiased, naive)
