"""Sampling from next-token logits: temperature, Gumbel-max, top-k, nucleus, typical, min-p.

Each truncation rule is a pure function from logits to logits (removed tokens get
``-inf``), and each sampler is a pure function of ``logits`` and an ``rng``: the same
generator state gives the same token. :func:`chi_square_test` checks a sampler
against the distribution it claims to draw from.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import ChiSquareTest, FloatArray, IntArray
from generativeaikit.decoding.utils import chi2_sf, log_softmax, softmax

__all__ = [
    "chi_square_test",
    "entropy",
    "gumbel_max",
    "gumbel_top_k",
    "min_p_filter",
    "process_logits",
    "sample",
    "sample_categorical",
    "sample_min_p",
    "sample_top_k",
    "sample_top_p",
    "sample_typical",
    "temperature_for_entropy",
    "temperature_scale",
    "top_k_filter",
    "top_p_filter",
    "typical_filter",
]


def _logits(logits: FloatArray) -> FloatArray:
    _validation.array(logits, "logits", ndim=1, kind="f", finite=False)
    if np.any(np.isnan(logits)) or np.any(logits == np.inf):
        raise ValueError("logits must not contain NaN or +inf")
    if not np.any(np.isfinite(logits)):
        raise ValueError("logits need at least one finite entry")
    return logits


def _keep(logits: FloatArray, keep: np.ndarray) -> FloatArray:
    out: FloatArray = np.where(keep, logits, -np.inf)
    return out


def _mass_before(sorted_probs: FloatArray) -> FloatArray:
    """Mass of the tokens ranked strictly before each one."""
    out: FloatArray = np.concatenate([[0.0], np.cumsum(sorted_probs)[:-1]])
    return out


def temperature_scale(logits: FloatArray, temperature: float) -> FloatArray:
    """``logits / temperature``; ``temperature=0`` keeps only the argmax (ties: lowest id).

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits; ``-inf`` marks a token that is ruled out.
    temperature : float
        Divisor, at least 0. Below 1 the distribution sharpens, above 1 it flattens.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` scaled logits. At ``temperature=0`` the argmax gets ``0`` and the rest ``-inf``.

    Examples
    --------
    >>> temperature_scale(np.array([1.0, 3.0]), 0.0).tolist()
    [-inf, 0.0]
    """
    _logits(logits)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a real number")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if temperature == 0:
        out = np.full_like(logits, -np.inf)
        out[int(np.argmax(logits))] = 0.0
        return out
    scaled: FloatArray = logits / temperature
    return scaled


def entropy(logits: FloatArray) -> float:
    """Shannon entropy :math:`-\\sum_x p(x) \\log p(x)` of ``softmax(logits)``.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits; ``-inf`` marks a token that is ruled out.

    Returns
    -------
    float
        The entropy in nats, from ``0`` to ``log(V)``.

    Examples
    --------
    >>> round(entropy(np.zeros(4)), 4)
    1.3863
    """
    _logits(logits)
    log_p = log_softmax(logits)
    kept = log_p[np.isfinite(log_p)]
    return max(0.0, -float(np.sum(np.exp(kept) * kept)))


def temperature_for_entropy(logits: FloatArray, target: float) -> float:
    """The temperature at which ``softmax(logits / T)`` has entropy ``target``.

    The entropy never falls with temperature, :math:`dH/dT = \\mathrm{Var}_T(\\ell) / T^3 \\ge 0`,
    so bisection on :math:`\\log T` finds the crossing.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits; ``-inf`` marks a token that is ruled out.
    target : float
        Entropy to reach, in nats. It must lie strictly between the limits for ``T -> 0``,
        the log of the number of tied maxima, and ``T -> inf``, the log of the number of
        possible tokens.

    Returns
    -------
    float
        The temperature, positive.

    Raises
    ------
    ValueError
        No temperature gives this entropy.

    Examples
    --------
    >>> logits = np.array([2.0, 1.0, 0.0])
    >>> T = temperature_for_entropy(logits, 1.0)
    >>> round(entropy(logits / T), 6)
    1.0
    """
    _logits(logits)
    finite = logits[np.isfinite(logits)]
    gaps: FloatArray = np.max(finite) - finite
    if not np.log(np.sum(gaps == 0)) < target < np.log(len(finite)):
        raise ValueError("target must lie strictly between the entropies at T = 0 and T = inf")
    lo, hi = np.log(np.min(gaps[gaps > 0])) - 10.0, np.log(np.max(gaps)) + 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if entropy(-gaps / np.exp(mid)) < target:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


def top_k_filter(logits: FloatArray, k: int) -> FloatArray:
    """Keep the ``k`` largest logits (Fan, Lewis and Dauphin, 2018).

    Ties at the boundary are broken towards the lower id, so exactly ``k`` survive.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits; ``-inf`` marks a token that is ruled out.
    k : int
        Number of tokens to keep, at least 1. A ``k`` above ``V`` removes nothing.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` logits, unchanged where kept and ``-inf`` elsewhere.

    Examples
    --------
    >>> top_k_filter(np.array([0.0, 2.0, 1.0]), 2).tolist()
    [-inf, 2.0, 1.0]
    """
    _logits(logits)
    _validation.integer(k, "k", minimum=1)
    order = np.argsort(-logits, kind="stable")
    keep = np.zeros(len(logits), dtype=bool)
    keep[order[:k]] = True
    return _keep(logits, keep & np.isfinite(logits))


def top_p_filter(logits: FloatArray, p: float) -> FloatArray:
    """Keep the smallest set of most likely tokens with total probability at least ``p``.

    Nucleus sampling (Holtzman et al., 2020). The most likely token always survives.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits; ``-inf`` marks a token that is ruled out.
    p : float
        Probability mass to cover, in ``[0, 1]``. At ``0`` only the most likely token is kept.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` logits, unchanged where kept and ``-inf`` elsewhere.

    Examples
    --------
    >>> top_p_filter(np.log(np.array([0.5, 0.3, 0.2])), 0.7).round(2).tolist()
    [-0.69, -1.2, -inf]
    """
    _validation.probability(p, "p")
    probs = softmax(_logits(logits))
    order = np.argsort(-probs, kind="stable")
    before = _mass_before(probs[order])
    keep = np.zeros(len(logits), dtype=bool)
    keep[order[before < p]] = True
    keep[order[0]] = True
    return _keep(logits, keep & (probs > 0))


def typical_filter(logits: FloatArray, mass: float) -> FloatArray:
    """Locally typical truncation (Meister et al., 2023).

    Rank tokens by :math:`|{-\\log p(x)} - H(p)|`, the distance of their surprisal from
    the entropy, and keep the smallest prefix of that ranking with mass at least
    ``mass``.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits; ``-inf`` marks a token that is ruled out.
    mass : float
        Probability mass to cover, in ``[0, 1]``. At ``0`` only the most typical token is kept.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` logits, unchanged where kept and ``-inf`` elsewhere. The most likely token may be
        among those removed.

    Examples
    --------
    >>> typical_filter(np.log(np.array([0.6, 0.3, 0.1])), 0.25).round(2).tolist()
    [-inf, -1.2, -inf]
    """
    _validation.probability(mass, "mass")
    logp = log_softmax(_logits(logits))
    probs = np.exp(logp)
    finite = probs > 0
    entropy = -np.sum(probs[finite] * logp[finite])
    distance = np.where(finite, np.abs(-logp - entropy), np.inf)
    order = np.argsort(distance, kind="stable")
    before = _mass_before(probs[order])
    keep = np.zeros(len(logits), dtype=bool)
    keep[order[before < mass]] = True
    keep[order[0]] = True
    return _keep(logits, keep & finite)


def min_p_filter(logits: FloatArray, p_base: float) -> FloatArray:
    """Keep tokens with :math:`p(x) \\ge p_\\text{base} \\cdot \\max_y p(y)` (Nguyen et al., 2025).

    The threshold scales with the model's confidence: a peaked distribution keeps few
    tokens, a flat one many.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits; ``-inf`` marks a token that is ruled out.
    p_base : float
        Threshold as a fraction of the largest probability, in ``[0, 1]``. At ``0`` nothing is
        removed, at ``1`` only the most likely tokens stay.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` logits, unchanged where kept and ``-inf`` elsewhere.

    Examples
    --------
    >>> min_p_filter(np.log(np.array([0.5, 0.3, 0.2])), 0.5).round(2).tolist()
    [-0.69, -1.2, -inf]
    """
    _validation.probability(p_base, "p_base")
    probs = softmax(_logits(logits))
    return _keep(logits, (probs >= p_base * np.max(probs)) & (probs > 0))


def process_logits(
    logits: FloatArray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    typical_p: float | None = None,
    min_p: float | None = None,
) -> FloatArray:
    """Apply temperature, then each truncation that is not ``None``, in the order of the arguments.

    Each rule sees the distribution left by the one before it, renormalised.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits; ``-inf`` marks a token that is ruled out.
    temperature : float
        Divisor for :func:`temperature_scale`; the default ``1.0`` changes nothing.
    top_k : int, optional
        Tokens to keep, for :func:`top_k_filter`.
    top_p : float, optional
        Nucleus mass, for :func:`top_p_filter`.
    typical_p : float, optional
        Typical mass, for :func:`typical_filter`.
    min_p : float, optional
        Fraction of the largest probability, for :func:`min_p_filter`.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` logits, with ``-inf`` for the removed tokens.
    """
    out = temperature_scale(logits, temperature)
    if top_k is not None:
        out = top_k_filter(out, top_k)
    if top_p is not None:
        out = top_p_filter(out, top_p)
    if typical_p is not None:
        out = typical_filter(out, typical_p)
    if min_p is not None:
        out = min_p_filter(out, min_p)
    return out


def sample_categorical(logits: FloatArray, rng: np.random.Generator) -> int:
    """Draw from ``softmax(logits)`` by the inverse CDF of one uniform.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` logits; a token at ``-inf`` is never drawn.
    rng : numpy.random.Generator
        Source of randomness; one uniform is consumed.

    Returns
    -------
    int
        The sampled token id.

    Examples
    --------
    >>> sample_categorical(np.array([0.0, -np.inf, 0.0]), np.random.default_rng(0))
    2
    """
    probs = softmax(_logits(logits))
    cdf = np.cumsum(probs)
    i = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
    return min(i, int(np.flatnonzero(probs > 0)[-1]))


def gumbel_max(logits: FloatArray, rng: np.random.Generator) -> int:
    """Draw from ``softmax(logits)`` as :math:`\\arg\\max_i (\\ell_i + G_i)`.

    :math:`G_i = -\\log(-\\log U_i)` are independent standard Gumbel variables
    (Gumbel, 1954); the argmax is exactly categorical with probabilities
    :math:`\\operatorname{softmax}(\\ell)`.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` logits; a token at ``-inf`` is never drawn.
    rng : numpy.random.Generator
        Source of randomness; ``V`` uniforms are consumed.

    Returns
    -------
    int
        The sampled token id.

    Examples
    --------
    >>> gumbel_max(np.array([0.0, 50.0]), np.random.default_rng(0))
    1
    """
    _logits(logits)
    g = -np.log(-np.log(rng.random(len(logits))))
    return int(np.argmax(logits + g))


def gumbel_top_k(logits: FloatArray, k: int, rng: np.random.Generator) -> IntArray:
    """``k`` distinct ids sampled without replacement by perturbing logits once.

    The top ``k`` of :math:`\\ell_i + G_i` (Kool, van Hoof and Welling, 2019).

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` logits; a token at ``-inf`` is never drawn.
    k : int
        Number of ids to draw, from 1 to the number of finite logits.
    rng : numpy.random.Generator
        Source of randomness; ``V`` uniforms are consumed.

    Returns
    -------
    numpy.ndarray
        ``(k,)`` distinct ids in the order they were drawn.
    """
    _logits(logits)
    _validation.integer(k, "k", minimum=1)
    if k > int(np.isfinite(logits).sum()):
        raise ValueError("k exceeds the number of tokens with finite logits")
    g = -np.log(-np.log(rng.random(len(logits))))
    out: IntArray = np.argsort(-(logits + g), kind="stable")[:k].astype(np.int64)
    return out


def sample_top_k(
    logits: FloatArray, k: int, rng: np.random.Generator, temperature: float = 1.0
) -> int:
    """Top-k sampling (Fan et al., 2018).

    Applies :func:`temperature_scale`, :func:`top_k_filter`, then :func:`sample_categorical`.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits.
    k : int
        Number of tokens to keep, at least 1.
    rng : numpy.random.Generator
        Source of randomness.
    temperature : float
        Divisor applied before the truncation, at least 0.

    Returns
    -------
    int
        The sampled token id.
    """
    return sample_categorical(top_k_filter(temperature_scale(logits, temperature), k), rng)


def sample_top_p(
    logits: FloatArray, p: float, rng: np.random.Generator, temperature: float = 1.0
) -> int:
    """Nucleus sampling (Holtzman et al., 2020).

    Applies :func:`temperature_scale`, :func:`top_p_filter`, then :func:`sample_categorical`.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits.
    p : float
        Probability mass to cover, in ``[0, 1]``.
    rng : numpy.random.Generator
        Source of randomness.
    temperature : float
        Divisor applied before the truncation, at least 0.

    Returns
    -------
    int
        The sampled token id.
    """
    return sample_categorical(top_p_filter(temperature_scale(logits, temperature), p), rng)


def sample_typical(
    logits: FloatArray, mass: float, rng: np.random.Generator, temperature: float = 1.0
) -> int:
    """Locally typical sampling (Meister et al., 2023).

    Applies :func:`temperature_scale`, :func:`typical_filter`, then :func:`sample_categorical`.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits.
    mass : float
        Probability mass to cover, in ``[0, 1]``.
    rng : numpy.random.Generator
        Source of randomness.
    temperature : float
        Divisor applied before the truncation, at least 0.

    Returns
    -------
    int
        The sampled token id.
    """
    return sample_categorical(typical_filter(temperature_scale(logits, temperature), mass), rng)


def sample_min_p(
    logits: FloatArray, p_base: float, rng: np.random.Generator, temperature: float = 1.0
) -> int:
    """Min-p sampling: temperature, then :func:`min_p_filter`, then sample.

    Nguyen et al. apply temperature after truncation; here it comes first, as in
    :func:`process_logits`, so all samplers share one order.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits.
    p_base : float
        Threshold as a fraction of the largest probability, in ``[0, 1]``.
    rng : numpy.random.Generator
        Source of randomness.
    temperature : float
        Divisor applied before the truncation, at least 0.

    Returns
    -------
    int
        The sampled token id.
    """
    return sample_categorical(min_p_filter(temperature_scale(logits, temperature), p_base), rng)


def sample(
    logits: FloatArray,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    typical_p: float | None = None,
    min_p: float | None = None,
) -> int:
    """Draw one id from the distribution that :func:`process_logits` leaves.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits.
    rng : numpy.random.Generator
        Source of randomness; one uniform is consumed.
    temperature : float
        Divisor for :func:`temperature_scale`; ``0`` is greedy decoding.
    top_k : int, optional
        Tokens to keep, for :func:`top_k_filter`.
    top_p : float, optional
        Nucleus mass, for :func:`top_p_filter`.
    typical_p : float, optional
        Typical mass, for :func:`typical_filter`.
    min_p : float, optional
        Fraction of the largest probability, for :func:`min_p_filter`.

    Returns
    -------
    int
        The sampled token id.
    """
    return sample_categorical(
        process_logits(logits, temperature, top_k, top_p, typical_p, min_p), rng
    )


def chi_square_test(samples: IntArray, probs: FloatArray) -> ChiSquareTest:
    """Pearson's chi-square test of integer ``samples`` against ``probs``.

    A sample from a zero-probability category makes the statistic infinite and the
    p-value 0.

    Parameters
    ----------
    samples : numpy.ndarray
        1-D array of ids into ``probs``, one per draw.
    probs : numpy.ndarray
        ``(V,)`` probabilities that sum to one, at least two of them positive.

    Returns
    -------
    ChiSquareTest
        The statistic, its degrees of freedom and p-value, and the observed and expected counts.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> p = np.array([0.5, 0.3, 0.2])
    >>> chi_square_test(rng.choice(3, 2000, p=p), p).p_value > 0.01
    True
    """
    _validation.array(samples, "samples", ndim=1, kind="iu")
    _validation.array(probs, "probs", ndim=1, kind="f")
    if np.any(probs < 0) or abs(probs.sum() - 1) > 1e-9:
        raise ValueError("probs must be non-negative and sum to 1")
    if len(samples) == 0 or np.min(samples) < 0 or np.max(samples) >= len(probs):
        raise ValueError("samples must be non-empty ids into probs")
    observed = np.bincount(samples, minlength=len(probs)).astype(np.float64)
    expected = probs * len(samples)
    support = probs > 0
    dof = int(support.sum()) - 1
    if dof < 1:
        raise ValueError("the test needs at least two categories with positive probability")
    if np.any(observed[~support] > 0):
        return ChiSquareTest(np.inf, dof, 0.0, observed, expected)
    stat = float(np.sum((observed[support] - expected[support]) ** 2 / expected[support]))
    return ChiSquareTest(stat, dof, chi2_sf(stat, dof), observed, expected)
