"""2D toy distributions for flows, diffusion, GANs and energy models.

Rings, the Gaussian mixture and the checkerboard come with their exact
log-density, so a model's likelihood can be compared with the truth. Moons and
spirals are noisy curves whose density has no closed form; their
``log_density`` is ``None``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = ["Points2D", "checkerboard", "gaussian_mixture", "moons", "rings", "spirals"]

FloatArray = npt.NDArray[np.float64]
LogDensity = Callable[[FloatArray], FloatArray]

_CHECKER_HALF_WIDTH = 2.0


@dataclass(frozen=True)
class Points2D:
    """Samples from a 2D distribution.

    Attributes
    ----------
    x
        ``(n, 2)`` points.
    labels
        ``(n,)`` component of each point (moon, arm, ring, mixture component or cell).
    log_density
        Maps ``(m, 2)`` points to their ``(m,)`` exact log-density, or ``None``
        when there is no closed form.
    """

    x: FloatArray
    labels: npt.NDArray[np.int64]
    log_density: LogDensity | None


def _check(n: int, seed: int) -> np.random.Generator:
    _validation.integer(n, "n", 1)
    _validation.seed(seed)
    return np.random.default_rng(seed)


def moons(n: int, noise: float = 0.1, seed: int = 0) -> Points2D:
    """Two interleaved half circles with Gaussian noise.

    The upper moon is the unit half circle; the lower one is its mirror image
    centred at ``(1, 0.5)``.

    Parameters
    ----------
    n
        Number of points.
    noise
        Standard deviation of the isotropic Gaussian noise (0 allowed).
    seed
        Random seed.

    Returns
    -------
    Points2D
        Points labelled 0 (upper) or 1 (lower); ``log_density`` is ``None``.

    References
    ----------
    The ``make_moons`` construction of scikit-learn (Pedregosa, F. et al., 2011,
    JMLR 12), rewritten here in NumPy.

    Examples
    --------
    >>> moons(3, seed=0).x.shape
    (3, 2)
    """
    rng = _check(n, seed)
    _validation.positive(noise + 1, "noise + 1")
    labels = rng.integers(0, 2, size=n)
    t = rng.uniform(0, np.pi, size=n)
    upper = np.stack([np.cos(t), np.sin(t)], axis=1)
    lower = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], axis=1)
    x = np.where(labels[:, None] == 0, upper, lower) + noise * rng.standard_normal((n, 2))
    return Points2D(x=x, labels=labels.astype(np.int64), log_density=None)


def spirals(
    n: int, noise: float = 0.05, arms: int = 2, turns: float = 1.0, seed: int = 0
) -> Points2D:
    """Interleaved Archimedean spiral arms with Gaussian noise.

    Arm ``j`` is ``r (cos(2 pi turns r + 2 pi j / arms), sin(...))`` for ``r`` uniform
    in [0, 1].

    Parameters
    ----------
    n
        Number of points.
    noise
        Standard deviation of the Gaussian noise (0 allowed).
    arms
        Number of arms.
    turns
        Revolutions of each arm.
    seed
        Random seed.

    Returns
    -------
    Points2D
        Points labelled by arm; ``log_density`` is ``None``.

    References
    ----------
    Lang, K. J. and Witbrock, M. J. (1988). Learning to tell two spirals apart.
    Proceedings of the Connectionist Models Summer School.

    Examples
    --------
    >>> sorted(set(spirals(50, arms=3, seed=0).labels.tolist()))
    [0, 1, 2]
    """
    rng = _check(n, seed)
    _validation.integer(arms, "arms", 1)
    _validation.positive(turns, "turns")
    labels = rng.integers(0, arms, size=n)
    r = rng.random(n)
    angle = 2 * np.pi * (turns * r + labels / arms)
    x = r[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    x = x + noise * rng.standard_normal((n, 2))
    return Points2D(x=x, labels=labels.astype(np.int64), log_density=None)


def _normal_pdf(z: FloatArray) -> FloatArray:
    out: FloatArray = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return out


def _rings_log_density(radii: FloatArray, noise: float, x: FloatArray) -> FloatArray:
    rho = np.hypot(x[:, 0], x[:, 1])[:, None]
    # radius R + noise * eps; a negative radius lands on the opposite side
    radial = (_normal_pdf((rho - radii) / noise) + _normal_pdf((rho + radii) / noise)) / noise
    with np.errstate(divide="ignore"):
        out: FloatArray = np.log(radial.mean(1) / (2 * np.pi * rho[:, 0]))
    return out


def rings(
    n: int, radii: tuple[float, ...] = (0.5, 1.0, 1.5), noise: float = 0.05, seed: int = 0
) -> Points2D:
    """Concentric rings with Gaussian radial noise, one ring per radius.

    A point picks a ring uniformly, an angle uniformly, and the radius
    ``R + noise * eps``. Its exact density is
    ``mean_R [phi((rho - R)/s) + phi((rho + R)/s)] / (2 pi s rho)`` at distance ``rho``.

    Parameters
    ----------
    n
        Number of points.
    radii
        Positive ring radii.
    noise
        Standard deviation ``s`` of the radius.
    seed
        Random seed.

    Returns
    -------
    Points2D
        Points labelled by ring, with their exact ``log_density``.

    Raises
    ------
    ValueError
        ``radii`` is empty or has a non-positive radius.

    References
    ----------
    The concentric-circles benchmark of normalizing-flow papers, e.g.
    Grathwohl, W. et al. (2019). FFJORD. ICLR.

    Examples
    --------
    >>> p = rings(10, radii=(1.0,), seed=0)
    >>> bool(p.log_density(np.array([[1.0, 0.0]]))[0] > p.log_density(np.array([[0.5, 0.0]]))[0])
    True
    """
    rng = _check(n, seed)
    _validation.positive(noise, "noise")
    if not radii:
        raise ValueError("radii must not be empty")
    for R in radii:
        _validation.positive(R, "radius")
    R_arr = np.array(radii, dtype=np.float64)
    labels = rng.integers(0, len(radii), size=n)
    theta = rng.uniform(0, 2 * np.pi, size=n)
    r = R_arr[labels] + noise * rng.standard_normal(n)
    x = r[:, None] * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return Points2D(
        x=x,
        labels=labels.astype(np.int64),
        log_density=partial(_rings_log_density, R_arr, noise),
    )


def _mixture_log_density(means: FloatArray, scale: float, x: FloatArray) -> FloatArray:
    d2 = ((x[:, None, :] - means[None]) ** 2).sum(-1)
    log_comp = -d2 / (2 * scale**2) - np.log(2 * np.pi * scale**2)
    top = log_comp.max(1, keepdims=True)
    out: FloatArray = (top + np.log(np.exp(log_comp - top).mean(1, keepdims=True)))[:, 0]
    return out


def gaussian_mixture(
    n: int, k: int = 8, radius: float = 2.0, scale: float = 0.2, seed: int = 0
) -> Points2D:
    """An equal-weight mixture of ``k`` isotropic Gaussians on a circle.

    Component ``j`` has mean ``radius (cos 2 pi j / k, sin 2 pi j / k)`` and standard
    deviation ``scale``: the standard mode-collapse test for GANs.

    Parameters
    ----------
    n
        Number of points.
    k
        Number of components.
    radius
        Radius of the circle of means.
    scale
        Standard deviation of each component.
    seed
        Random seed.

    Returns
    -------
    Points2D
        Points labelled by component, with their exact ``log_density``.

    References
    ----------
    Metz, L. et al. (2017). Unrolled generative adversarial networks. ICLR.

    Examples
    --------
    >>> p = gaussian_mixture(4, k=2, seed=0)
    >>> p.log_density(np.array([[2.0, 0.0]])).round(3).tolist()
    [0.688]
    """
    rng = _check(n, seed)
    _validation.integer(k, "k", 1)
    _validation.positive(radius, "radius")
    _validation.positive(scale, "scale")
    angles = 2 * np.pi * np.arange(k) / k
    means = radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    labels = rng.integers(0, k, size=n)
    x = means[labels] + scale * rng.standard_normal((n, 2))
    return Points2D(
        x=x, labels=labels.astype(np.int64), log_density=partial(_mixture_log_density, means, scale)
    )


def _checker_log_density(cells: int, x: FloatArray) -> FloatArray:
    h = _CHECKER_HALF_WIDTH
    inside = (np.abs(x) <= h).all(1)
    idx = np.clip(np.floor((x + h) * cells / (2 * h)), 0, cells - 1).astype(np.int64)
    black = (idx.sum(1) % 2 == 0) & inside
    out: FloatArray = np.where(black, -np.log(2 * h * h), -np.inf)
    return out


def checkerboard(n: int, cells: int = 4, seed: int = 0) -> Points2D:
    """Uniform points on the even cells of a ``cells x cells`` board on [-2, 2]^2.

    The even cells cover half of the square's area 16, so the density is 1/8 on
    them and 0 elsewhere.

    Parameters
    ----------
    n
        Number of points.
    cells
        Cells per side; even.
    seed
        Random seed.

    Returns
    -------
    Points2D
        Points labelled by cell index ``row * cells + col``, with their exact ``log_density``.

    Raises
    ------
    ValueError
        ``cells`` is odd.

    References
    ----------
    Grathwohl, W. et al. (2019). FFJORD: free-form continuous dynamics for
    scalable reversible generative models. ICLR.

    Examples
    --------
    >>> p = checkerboard(5, seed=0)
    >>> bool(np.allclose(p.log_density(p.x), np.log(1 / 8)))
    True
    """
    rng = _check(n, seed)
    _validation.integer(cells, "cells", 2)
    if cells % 2:
        raise ValueError("cells must be even")
    i = rng.integers(0, cells, size=n)
    j = 2 * rng.integers(0, cells // 2, size=n) + i % 2
    w = 2 * _CHECKER_HALF_WIDTH / cells
    x = -_CHECKER_HALF_WIDTH + (np.stack([i, j], axis=1) + rng.random((n, 2))) * w
    return Points2D(
        x=x,
        labels=(i * cells + j).astype(np.int64),
        log_density=partial(_checker_log_density, cells),
    )
