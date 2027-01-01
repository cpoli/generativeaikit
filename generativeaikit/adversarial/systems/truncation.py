"""The truncation trick: trade diversity for fidelity at sampling time.

BigGAN (Brock, Donahue and Simonyan 2019, sec. 3.1) samples ``z`` from a normal
truncated to ``|z_i| <= a``, resampling values outside the threshold. Each coordinate
then has variance

.. math::

    \\operatorname{Var}(z_i) = 1 - \\frac{2 a \\, \\varphi(a)}{2 \\Phi(a) - 1},

which shrinks to 0 as ``a -> 0``. StyleGAN (Karras et al. 2019, sec. 3.2) truncates in
``w``-space instead, ``w' = \\bar w + \\psi (w - \\bar w)``.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = [
    "pairwise_diversity",
    "truncate_w",
    "truncated_normal",
    "truncated_normal_variance",
]

Array = npt.NDArray[np.float64]


def truncated_normal_variance(threshold: float) -> float:
    """``1 - 2 a phi(a) / (2 Phi(a) - 1)``, the variance of ``N(0, 1)`` given ``|z| <= a``.

    Parameters
    ----------
    threshold : float
        The bound ``a``, positive, in standard deviations.

    Returns
    -------
    float
        The variance, between 0 and 1.

    Examples
    --------
    >>> round(truncated_normal_variance(1.0), 4)
    0.2911
    >>> round(truncated_normal_variance(40.0), 6)
    1.0
    """
    _validation.positive(threshold, "threshold")
    a = float(threshold)
    pdf = math.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)
    mass = math.erf(a / math.sqrt(2))  # 2 Phi(a) - 1
    return 1.0 - 2.0 * a * pdf / mass


def truncated_normal(
    shape: tuple[int, ...], threshold: float, rng: np.random.Generator | int = 0
) -> Array:
    """Standard normal samples with every entry resampled until ``|z| <= threshold``.

    Parameters
    ----------
    shape : tuple of int
        Shape of the sample.
    threshold : float
        The bound on ``|z|``, positive. Small values resample many times.
    rng : Generator or int
        Random generator or seed.

    Returns
    -------
    ndarray
        Samples of shape ``shape``.

    Examples
    --------
    >>> z = truncated_normal((1000, 4), 0.5, rng=0)
    >>> bool(np.abs(z).max() <= 0.5)
    True
    """
    _validation.positive(threshold, "threshold")
    gen = np.random.default_rng(rng)
    z = gen.normal(size=shape)
    bad = np.abs(z) > threshold
    while bad.any():
        z[bad] = gen.normal(size=int(bad.sum()))
        bad = np.abs(z) > threshold
    return z


def truncate_w(w: npt.ArrayLike, w_mean: npt.ArrayLike, psi: float) -> Array:
    """``w_mean + psi (w - w_mean)``: StyleGAN's truncation in ``w``-space.

    Parameters
    ----------
    w : array_like
        ``(..., w_dim)`` intermediate latents.
    w_mean : array_like
        ``(w_dim,)`` mean of ``w`` over many latents.
    psi : float
        Truncation strength in ``[0, 1]``: 1 leaves ``w`` unchanged, 0 returns the mean.

    Returns
    -------
    ndarray
        Truncated latents, in the shape of ``w``.

    Examples
    --------
    >>> truncate_w([[2.0, 4.0]], [0.0, 2.0], 0.5).tolist()
    [[1.0, 3.0]]
    """
    _validation.probability(psi, "psi")
    w_arr, mean = np.asarray(w, dtype=np.float64), np.asarray(w_mean, dtype=np.float64)
    return mean + psi * (w_arr - mean)


def pairwise_diversity(samples: npt.ArrayLike) -> float:
    """Mean Euclidean distance between distinct pairs of flattened samples.

    Parameters
    ----------
    samples : array_like
        ``(n, ...)`` samples, with ``n`` at least 2.

    Returns
    -------
    float
        The mean distance, in the units of the samples; 0 when all are equal.

    Raises
    ------
    ValueError
        There are fewer than 2 samples.

    Examples
    --------
    >>> pairwise_diversity([[0.0, 0.0], [3.0, 4.0]])
    5.0
    """
    x = np.asarray(samples, dtype=np.float64)
    _validation.array(x, "samples", finite=True)
    n = x.shape[0]
    if n < 2:
        raise ValueError("pairwise_diversity needs at least 2 samples")
    flat = x.reshape(n, -1)
    sq = (flat * flat).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * flat @ flat.T, 0.0)
    return float(np.sqrt(d2)[np.triu_indices(n, 1)].mean())
