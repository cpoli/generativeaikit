"""Neural spline flows (Durkan, Bekasov, Murray and Papamakarios 2019).

A rational-quadratic spline is a monotone piecewise map of ``[-B, B]`` onto itself
through ``K + 1`` knots ``(x^k, y^k)`` with positive derivatives ``delta^k`` at the
knots. Inside bin ``k``, with ``xi = (x - x^k) / w^k`` and slope ``s = h^k / w^k``,

``y = y^k + h^k (s xi^2 + delta^k xi (1 - xi)) / (s + (delta^{k+1} + delta^k - 2 s)
xi (1 - xi))``

(their eq. 4). The derivative is closed form, the inverse is the root of a
quadratic, and the map is far more flexible than an affine coupling at the same cost.
Outside ``[-B, B]`` the map is the identity, with boundary derivatives fixed to 1 so
the whole map is continuously differentiable.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.systems.coupling import _Coupling

__all__ = ["RQSplineCoupling", "rq_spline"]

MIN_BIN = 1e-3
"""Smallest bin width and height, as a fraction of the interval."""
MIN_DERIVATIVE = 1e-3
"""Smallest knot derivative."""

_ALL = slice(None)


def _knots(raw: nn.Tensor, bound: float) -> nn.Tensor:
    """``K + 1`` increasing knots on ``[-B, B]`` from ``(..., K)`` unnormalized bin sizes."""
    K = raw.shape[-1]
    sizes = (nn.softmax(raw, axis=-1) * (1 - MIN_BIN * K) + MIN_BIN) * (2 * bound)
    tri = np.triu(np.ones((K, K + 1)), 1)  # cumulative sum with a leading zero
    return sizes @ tri - bound


def _gather(t: nn.Tensor, idx: npt.NDArray[np.int64]) -> nn.Tensor:
    n, m = idx.shape
    return nn.getitem(t, (np.arange(n)[:, None], np.arange(m)[None, :], idx))


def rq_spline(
    x: nn.Tensor, params: nn.Tensor, bound: float = 3.0, inverse: bool = False
) -> tuple[nn.Tensor, nn.Tensor]:
    """Apply an elementwise rational-quadratic spline (or its inverse) and its log-derivative.

    Parameters
    ----------
    x : ~generativeaikit.neural.Tensor
        ``(n, m)`` inputs.
    params : ~generativeaikit.neural.Tensor
        ``(n, m, 3K - 1)`` unnormalized widths, heights and interior derivatives.
    bound : float
        The half-width ``B`` of the spline's interval; the map is the identity outside.
    inverse : bool
        Apply the inverse spline.

    Returns
    -------
    y : ~generativeaikit.neural.Tensor
        ``(n, m)`` outputs.
    log_det : ~generativeaikit.neural.Tensor
        ``(n,)`` sum of ``log |dy/dx|`` over the ``m`` coordinates.

    Examples
    --------
    >>> x = nn.Tensor(np.array([[-1.0, 0.5, 4.0]]))
    >>> p = nn.Tensor(np.random.default_rng(0).normal(size=(1, 3, 3 * 4 - 1)))
    >>> y, ld = rq_spline(x, p)
    >>> back, ld_inv = rq_spline(y, p, inverse=True)
    >>> bool(np.allclose(back.data, x.data) and np.allclose(ld.data, -ld_inv.data))
    True
    """
    K = (params.shape[-1] + 1) // 3
    cx = _knots(nn.getitem(params, (_ALL, _ALL, slice(0, K))), bound)
    cy = _knots(nn.getitem(params, (_ALL, _ALL, slice(K, 2 * K))), bound)
    raw_d = nn.getitem(params, (_ALL, _ALL, slice(2 * K, 3 * K - 1)))
    ones = nn.Tensor(np.ones((*x.shape, 1)))
    deriv = nn.concat([ones, nn.log(1.0 + nn.exp(raw_d)) + MIN_DERIVATIVE, ones], axis=-1)

    inside = np.abs(x.data) < bound
    xin = nn.where(inside, x, 0.0)
    knots = cy if inverse else cx
    k = np.clip((knots.data[..., 1:-1] <= xin.data[..., None]).sum(axis=-1), 0, K - 1)
    xk, yk = _gather(cx, k), _gather(cy, k)
    wk, hk = _gather(cx, k + 1) - xk, _gather(cy, k + 1) - yk
    dk, dk1 = _gather(deriv, k), _gather(deriv, k + 1)
    s = hk / wk
    curv = dk1 + dk - s * 2.0
    if inverse:
        r = xin - yk
        a = hk * (s - dk) + r * curv
        b = hk * dk - r * curv
        c = s * r * -1.0
        xi = c * 2.0 / (b * -1.0 - (b * b - a * c * 4.0) ** 0.5)
        y = xk + xi * wk
    else:
        xi = (xin - xk) / wk
        y = yk + hk * (s * xi * xi + dk * xi * (1.0 - xi)) / (s + curv * xi * (1.0 - xi))
    one_m = 1.0 - xi
    den = s + curv * xi * one_m
    slope = s * s * (dk1 * xi * xi + s * xi * one_m * 2.0 + dk * one_m * one_m) / (den * den)
    log_slope = nn.log(slope) * (-1.0 if inverse else 1.0)
    out = nn.where(inside, y, x)
    return out, nn.where(inside, log_slope, 0.0).sum(axis=1)


class RQSplineCoupling(_Coupling):
    """A coupling layer whose elementwise map is a rational-quadratic spline.

    Parameters
    ----------
    dim : int
        Dimension, at least 2.
    hidden : sequence of int
        Hidden widths of the conditioner computing ``3K - 1`` spline parameters per
        transformed coordinate.
    bins : int
        Number of spline bins ``K``.
    bound : float
        Half-width ``B`` of the spline interval.
    parity : int
        0 keeps the first half fixed, 1 the second half.
    rng : Generator or int
        Initialization seed.

    Raises
    ------
    ValueError
        ``dim < 2``.

    Examples
    --------
    >>> f = RQSplineCoupling(2, bins=6, rng=0)
    >>> x = np.random.default_rng(1).normal(size=(4, 2)) * 2
    >>> bool(np.allclose(f.inverse(f.forward(x)).data, x))
    True
    """

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        bins: int = 8,
        bound: float = 3.0,
        parity: int = 0,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        self.outputs_per_dim = 3 * bins - 1
        super().__init__(dim, hidden, parity, rng)
        self.bins, self.bound = bins, bound

    def _spline(self, x: nn.Tensor, inverse: bool) -> tuple[nn.Tensor, nn.Tensor]:
        xa, xb, raw = self._parts(x)
        params = nn.reshape(raw, (x.shape[0], len(self.change), self.outputs_per_dim))
        yb, ld = rq_spline(xb, params, self.bound, inverse)
        return self._join(xa, yb), ld

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Apply the spline to one half of the coordinates, given the other half.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` sums of the log-slopes of the spline, in nats.
        """
        return self._spline(x, inverse=False)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Apply the inverse spline, in closed form, with one evaluation of the conditioner.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` sums of the log-slopes of the inverse spline, in nats.
        """
        return self._spline(z, inverse=True)
