"""Iterative Gaussianization (Chen and Gopinath 2000).

Each layer rotates the data, then Gaussianizes every coordinate on its own: a kernel
density estimate's CDF ``F_j`` maps ``y_j`` to a uniform, and the normal quantile maps
the uniform to ``z_j = Phi^{-1}(F_j(y_j))``. Rotations are volume preserving and the
marginal maps are monotone, so the log-determinant is
``sum_j [log f_j(y_j) - log phi(z_j)]``. Repeating rotation and marginal
Gaussianization drives any density towards a standard normal, without gradients: the
first flow, fitted layer by layer with NumPy alone.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow, FlowSequence, GaussianizationResult
from generativeaikit.flows.utils import normal_cdf, normal_ppf

__all__ = ["MarginalGaussianization", "fit_gaussianization", "gaussianity"]

Array = npt.NDArray[np.float64]

_CLIP = 1e-12
_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


class MarginalGaussianization(Flow):
    """One Gaussianization layer: ``z = Phi^{-1}(F(x R))`` coordinate by coordinate.

    Parameters
    ----------
    data : array_like
        ``(n, d)`` sample the layer is fitted to; at most ``centers`` rows become the
        Gaussian kernel centres.
    rotation : array_like or None
        ``(d, d)`` orthogonal matrix; ``None`` is the identity.
    centers : int
        Maximum number of kernel centres per coordinate.
    seed : int
        Subsampling seed.

    Notes
    -----
    The bandwidth is Silverman's rule ``1.06 sigma n^{-1/5}``. Uniforms are clipped to
    ``[1e-12, 1 - 1e-12]``. The inverse solves ``F_j(y_j) = Phi(z_j)`` by 60 steps of
    bisection. Nothing here is trained by gradients.

    Examples
    --------
    >>> x = np.random.default_rng(0).exponential(size=(200, 2))
    >>> f = MarginalGaussianization(x)
    >>> bool(np.allclose(f.inverse(f.forward(x[:5])).data, x[:5]))
    True
    """

    def __init__(
        self,
        data: npt.ArrayLike,
        rotation: npt.ArrayLike | None = None,
        centers: int = 200,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        X = np.asarray(data, dtype=np.float64)
        self.dim = X.shape[1]
        self.rotation = np.eye(self.dim) if rotation is None else np.asarray(rotation, float)
        Y = X @ self.rotation
        if len(Y) > centers:
            Y = Y[np.random.default_rng(seed).choice(len(Y), size=centers, replace=False)]
        self.centers = Y
        self.bandwidth = 1.06 * Y.std(axis=0) * len(Y) ** -0.2

    def _cdf_pdf(self, y: Array) -> tuple[Array, Array]:
        s = (y[:, None, :] - self.centers[None]) / self.bandwidth
        cdf = normal_cdf(s).mean(axis=1)
        pdf = np.exp(-0.5 * s * s).mean(axis=1) / (self.bandwidth * math.sqrt(2 * math.pi))
        return np.clip(cdf, _CLIP, 1 - _CLIP), pdf

    def _log_det(self, y: Array, z: Array) -> Array:
        pdf = self._cdf_pdf(y)[1]
        return np.asarray((np.log(pdf) + 0.5 * z * z + _LOG_SQRT_2PI).sum(axis=1))

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Rotate the data, then map each coordinate to a standard normal.

        The result is a constant: no gradient reaches ``x``.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` values of ``sum_j [log f_j(y_j) - log phi(z_j)]``, in nats.
        """
        y = x.data @ self.rotation
        z = normal_ppf(self._cdf_pdf(y)[0])
        return nn.Tensor(z), nn.Tensor(self._log_det(y, z))

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Undo each marginal map by bisection, then rotate back.

        The result is a constant: no gradient reaches ``z``.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` values of minus the forward log-determinant at ``x``, in nats.
        """
        target = np.clip(normal_cdf(z.data), _CLIP, 1 - _CLIP)
        span = 10 * self.bandwidth
        lo = np.broadcast_to(self.centers.min(axis=0) - span, target.shape).copy()
        hi = np.broadcast_to(self.centers.max(axis=0) + span, target.shape).copy()
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self._cdf_pdf(mid)[0] < target
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        y = 0.5 * (lo + hi)
        zc = normal_ppf(self._cdf_pdf(y)[0])
        return nn.Tensor(y @ self.rotation.T), nn.Tensor(-self._log_det(y, zc))


def gaussianity(z: npt.ArrayLike) -> float:
    """Mean ``|skewness| + |excess kurtosis|`` over the coordinates; 0 for a Gaussian.

    Parameters
    ----------
    z : array_like
        ``(n, d)`` sample.

    Returns
    -------
    float
        The score, dimensionless. Sampling noise keeps it slightly above 0 even for
        Gaussian data.

    Examples
    --------
    >>> z = np.random.default_rng(0).normal(size=(20000, 2))
    >>> bool(gaussianity(z) < 0.1)
    True
    """
    Z = np.asarray(z, dtype=np.float64)
    s = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    return float(np.abs((s**3).mean(axis=0)).mean() + np.abs((s**4).mean(axis=0) - 3).mean())


def _random_rotation(d: int, gen: np.random.Generator) -> Array:
    q, r = np.linalg.qr(gen.normal(size=(d, d)))
    return np.asarray(q * np.sign(np.diag(r)))


def fit_gaussianization(
    data: npt.ArrayLike,
    iterations: int = 10,
    rotation: str = "random",
    centers: int = 200,
    seed: int = DEFAULT_SEED,
) -> GaussianizationResult:
    """Fit ``iterations`` rotation plus marginal Gaussianization layers greedily.

    Parameters
    ----------
    data : array_like
        ``(n, d)`` sample.
    iterations : int
        Number of layers.
    rotation : {"random", "pca", "none"}
        Haar-random rotations (Chen and Gopinath's choice that guarantees
        convergence), principal axes of the current sample, or none.
    centers : int
        Kernel centres per layer.
    seed : int
        Rotation and subsampling seed.

    Returns
    -------
    GaussianizationResult
        The flow and, after each layer, the training NLL and :func:`gaussianity`.

    Raises
    ------
    ValueError
        An unknown ``rotation``.

    Examples
    --------
    >>> x = np.random.default_rng(0).exponential(size=(300, 2))
    >>> r = fit_gaussianization(x, iterations=3)
    >>> bool(r.gaussianity[-1] < gaussianity(x))
    True
    """
    if rotation not in ("random", "pca", "none"):
        raise ValueError(f"rotation must be 'random', 'pca' or 'none', not {rotation!r}")
    Z = np.asarray(data, dtype=np.float64)
    d = Z.shape[1]
    gen = np.random.default_rng(seed)
    layers: list[Flow] = []
    total = np.zeros(len(Z))
    nll, gauss = np.empty(iterations), np.empty(iterations)
    for i in range(iterations):
        if rotation == "random":
            R = _random_rotation(d, gen)
        elif rotation == "pca":
            R = np.linalg.eigh(np.cov(Z.T))[1]
        else:
            R = np.eye(d)
        layer = MarginalGaussianization(Z, R, centers=centers, seed=int(gen.integers(2**31)))
        z, ld = layer.forward_and_log_det(nn.Tensor(Z))
        Z, total = z.data, total + ld.data
        layers.append(layer)
        nll[i] = -float(((-0.5 * Z * Z).sum(axis=1) - d * _LOG_SQRT_2PI + total).mean())
        gauss[i] = gaussianity(Z)
    return GaussianizationResult(flow=FlowSequence(layers), nll=nll, gaussianity=gauss)
