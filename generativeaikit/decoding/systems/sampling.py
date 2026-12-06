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


def top_k_filter(logits: FloatArray, k: int) -> FloatArray:
    """Keep the ``k`` largest logits (Fan, Lewis and Dauphin, 2018).

    Ties at the boundary are broken towards the lower id, so exactly ``k`` survive.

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
    """Apply temperature, then each truncation that is not ``None``, in that order."""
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

    >>> gumbel_max(np.array([0.0, 50.0]), np.random.default_rng(0))
    1
    """
    _logits(logits)
    g = -np.log(-np.log(rng.random(len(logits))))
    return int(np.argmax(logits + g))


def gumbel_top_k(logits: FloatArray, k: int, rng: np.random.Generator) -> IntArray:
    """``k`` distinct ids sampled without replacement by perturbing logits once.

    The top ``k`` of :math:`\\ell_i + G_i` (Kool, van Hoof and Welling, 2019).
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
    """Top-k sampling: :func:`top_k_filter` then :func:`sample_categorical`."""
    return sample_categorical(top_k_filter(temperature_scale(logits, temperature), k), rng)


def sample_top_p(
    logits: FloatArray, p: float, rng: np.random.Generator, temperature: float = 1.0
) -> int:
    """Nucleus sampling: :func:`top_p_filter` then :func:`sample_categorical`."""
    return sample_categorical(top_p_filter(temperature_scale(logits, temperature), p), rng)


def sample_typical(
    logits: FloatArray, mass: float, rng: np.random.Generator, temperature: float = 1.0
) -> int:
    """Locally typical sampling: :func:`typical_filter` then :func:`sample_categorical`."""
    return sample_categorical(typical_filter(temperature_scale(logits, temperature), mass), rng)


def sample_min_p(
    logits: FloatArray, p_base: float, rng: np.random.Generator, temperature: float = 1.0
) -> int:
    """Min-p sampling: temperature, then :func:`min_p_filter`, then sample.

    Nguyen et al. apply temperature after truncation; here it comes first, as in
    :func:`process_logits`, so all samplers share one order.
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
    """Draw one id after :func:`process_logits`."""
    return sample_categorical(
        process_logits(logits, temperature, top_k, top_p, typical_p, min_p), rng
    )


def chi_square_test(samples: IntArray, probs: FloatArray) -> ChiSquareTest:
    """Pearson's chi-square test of integer ``samples`` against ``probs``.

    A sample from a zero-probability category makes the statistic infinite and the
    p-value 0.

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
