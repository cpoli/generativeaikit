"""Helpers for :mod:`generativeaikit.adversarial`: mixture samplers, mode coverage and code
statistics."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.adversarial.core.base import ModeCoverage

__all__ = [
    "factor_patterns",
    "mixture_means",
    "mixture_sampler",
    "mode_coverage",
    "multi_information",
    "one_hot",
    "outlines",
]

Array = npt.NDArray[np.float64]
Sampler = Callable[[np.random.Generator, int], Array]


def mixture_means(k: int = 8, radius: float = 2.0) -> Array:
    """The ``(k, 2)`` means ``radius (cos 2 pi j / k, sin 2 pi j / k)`` of the ring mixture.

    These are the means of ``generativeaikit.datasets.gaussian_mixture``, the benchmark of
    Metz et al. (2017, sec. 3.1).

    Parameters
    ----------
    k : int
        Number of modes.
    radius : float
        Radius of the ring, positive.

    Returns
    -------
    ndarray
        ``(k, 2)`` means, counterclockwise from ``(radius, 0)``.

    Examples
    --------
    >>> mixture_means(4, 1.0).round(6).tolist()
    [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [-0.0, -1.0]]
    """
    _validation.integer(k, "k", minimum=1)
    _validation.positive(radius, "radius")
    angles = 2 * np.pi * np.arange(k) / k
    return np.asarray(radius * np.stack([np.cos(angles), np.sin(angles)], axis=1))


def mixture_sampler(k: int = 8, radius: float = 2.0, scale: float = 0.05) -> Sampler:
    """A ``sample(rng, batch) -> (batch, 2)`` draw from an equal-weight ring of Gaussians.

    Parameters
    ----------
    k : int
        Number of modes.
    radius : float
        Radius of the ring, positive.
    scale : float
        Standard deviation of each mode, positive.

    Returns
    -------
    callable
        ``sample(rng, batch)``, which returns ``(batch, 2)`` points.

    Examples
    --------
    >>> import numpy as np
    >>> sample = mixture_sampler(8, scale=0.01)
    >>> x = sample(np.random.default_rng(0), 1000)
    >>> x.shape, bool(np.allclose(np.linalg.norm(x, axis=1).mean(), 2.0, atol=0.01))
    ((1000, 2), True)
    """
    means = mixture_means(k, radius)
    _validation.positive(scale, "scale")

    def sample(rng: np.random.Generator, batch: int) -> Array:
        j = rng.integers(k, size=batch)
        return np.asarray(means[j] + scale * rng.normal(size=(batch, 2)))

    return sample


def mode_coverage(
    samples: Array,
    means: Array,
    scale: float,
    threshold: float = 3.0,
    min_fraction: float = 0.1,
) -> ModeCoverage:
    """Count the samples near each mode of a mixture, the coverage measure of Metz et al. (2017).

    A sample is *high quality* when it lies within ``threshold`` standard deviations of
    its nearest mean; a mode is *covered* when it holds at least ``min_fraction`` of the
    ``n / k`` high-quality samples it would get if the generator matched the mixture.

    Parameters
    ----------
    samples : ndarray
        ``(n, d)`` generated points.
    means : ndarray
        ``(k, d)`` mixture means.
    scale : float
        Component standard deviation.
    threshold : float
        Radius in standard deviations.
    min_fraction : float
        Fraction of the fair share a mode needs to count as covered.

    Returns
    -------
    ModeCoverage

    Examples
    --------
    >>> import numpy as np
    >>> means = mixture_means(4, 1.0)
    >>> cov = mode_coverage(np.repeat(means[:2], 10, axis=0), means, scale=0.1)
    >>> cov.counts.tolist(), cov.covered, cov.high_quality
    ([10, 10, 0, 0], 2, 1.0)
    """
    means = _validation.array(means, "means", ndim=2, kind="f")
    samples = _validation.array(samples, "samples", shape=(None, means.shape[1]), kind="f")
    _validation.positive(scale, "scale")
    _validation.positive(threshold, "threshold")
    _validation.probability(min_fraction, "min_fraction")
    d = np.linalg.norm(samples[:, None, :] - means[None, :, :], axis=2)
    nearest = d.argmin(axis=1)
    good = d[np.arange(len(samples)), nearest] <= threshold * scale
    k = len(means)
    counts = np.bincount(nearest[good], minlength=k).astype(np.int64)
    covered = int(np.sum(counts >= min_fraction * len(samples) / k)) if len(samples) else 0
    quality = float(good.mean()) if len(samples) else 0.0
    return ModeCoverage(counts=counts, covered=covered, high_quality=quality)


def one_hot(labels: npt.ArrayLike, num_classes: int) -> Array:
    """``(n, num_classes)`` one-hot rows of integer ``labels``.

    Parameters
    ----------
    labels : array_like
        Integer labels in ``range(num_classes)``; flattened to ``(n,)``.
    num_classes : int
        Number of classes.

    Returns
    -------
    ndarray
        ``(n, num_classes)`` rows, each with a single 1.

    Raises
    ------
    ValueError
        A label is out of range.

    Examples
    --------
    >>> one_hot([2, 0], 3).tolist()
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    """
    _validation.integer(num_classes, "num_classes", minimum=1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if y.size and (np.min(y) < 0 or np.max(y) >= num_classes):
        raise ValueError("labels must lie in [0, num_classes)")
    return np.eye(num_classes)[y]


def factor_patterns(factors: int = 2, dim: int = 6, seed: int = 0) -> Array:
    """``2**factors`` inputs, one per setting of independent binary factors, in ``dim`` units.

    Row ``r`` renders the bits of ``r`` (most significant first) through a fixed random
    ``tanh`` layer, so no input unit is itself a factor: an encoder has to discover them.

    Parameters
    ----------
    factors : int
        Number of binary factors.
    dim : int
        Number of input units.
    seed : int
        Seed of the random layer.

    Returns
    -------
    ndarray
        ``(2**factors, dim)`` patterns with values in ``(-1, 1)``.

    Examples
    --------
    >>> factor_patterns(2, 6).shape
    (4, 6)
    """
    _validation.integer(factors, "factors", minimum=1)
    _validation.integer(dim, "dim", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    bits = (np.arange(2**factors)[:, None] >> np.arange(factors)[::-1]) & 1
    M = rng.normal(size=(factors, dim))
    return np.asarray(np.tanh(2 * bits @ M + 0.3 * rng.normal(size=dim)))


def _entropy(rows: npt.NDArray[np.int64]) -> float:
    _, counts = np.unique(rows, axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def multi_information(codes: npt.ArrayLike, threshold: float = 0.5) -> float:
    """``sum_i H(b_i) - H(b)`` in bits for the binarized codes ``b = codes > threshold``.

    Zero exactly when the empirical code units are independent: the factorial code that
    predictability minimization seeks (Schmidhuber 1992).

    Parameters
    ----------
    codes : array_like
        ``(n, units)`` code activations, one row per input.
    threshold : float
        A unit counts as on above this value.

    Returns
    -------
    float
        The redundancy in bits, at least 0.

    Examples
    --------
    >>> multi_information([[0, 0], [0, 1], [1, 0], [1, 1]])
    0.0
    >>> multi_information([[0, 0], [1, 1]])
    1.0
    """
    c = _validation.array(np.asarray(codes, dtype=float), "codes", ndim=2)
    if c.shape[0] == 0:
        raise ValueError("codes must have at least one row")
    b = (c > threshold).astype(np.int64)
    marginal = sum(_entropy(b[:, [i]]) for i in range(b.shape[1]))
    return abs(marginal - _entropy(b))


def outlines(masks: npt.ArrayLike) -> Array:
    """The boundary of binary masks ``(..., H, W)``: on-pixels with an off 4-neighbour.

    Pixels outside the image count as off, so a mask touching the border is outlined
    there too. The pix2pix example translates these outlines back into silhouettes.

    Parameters
    ----------
    masks : array_like
        ``(..., H, W)`` masks; values above 0 are on.

    Returns
    -------
    ndarray
        The shape of ``masks``, 1 on the outline and 0 elsewhere.

    Examples
    --------
    >>> import numpy as np
    >>> outlines(np.ones((3, 3))).astype(int).tolist()
    [[1, 1, 1], [1, 0, 1], [1, 1, 1]]
    """
    m = np.asarray(masks) > 0
    if m.ndim < 2:
        raise ValueError("masks must have at least 2 dimensions")
    pad = np.pad(m, [(0, 0)] * (m.ndim - 2) + [(1, 1), (1, 1)])
    inner = (
        pad[..., 1:-1, 1:-1]
        & pad[..., :-2, 1:-1]
        & pad[..., 2:, 1:-1]
        & pad[..., 1:-1, :-2]
        & pad[..., 1:-1, 2:]
    )
    return (m & ~inner).astype(np.float64)
