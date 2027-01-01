"""Planar flows (Rezende and Mohamed 2015, "Variational inference with normalizing flows").

A planar layer bends space along one hyperplane: ``x = z + u_hat tanh(w^T z + b)``. Its
Jacobian is a rank-one update of the identity, so the matrix determinant lemma gives
``det = 1 + u_hat^T psi(z)`` with ``psi = (1 - tanh^2) w`` in ``O(d)``. The constraint
``w^T u_hat >= -1`` keeps the map invertible; it is enforced by reparameterizing
``u_hat = u + (m(w^T u) - w^T u) w / |w|^2`` with ``m(a) = -1 + log(1 + e^a)``.

The cheap direction is sampling (:meth:`~PlanarFlow.inverse`), the one variational
inference needs. Density evaluation (:meth:`~PlanarFlow.forward`) solves the scalar
equation ``w^T x = a + w^T u_hat tanh(a + b)`` for ``a = w^T z``, which is monotone,
by bisection.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow

__all__ = ["PlanarFlow"]


class PlanarFlow(Flow):
    """One planar layer ``x = z + u_hat tanh(w^T z + b)`` (sampling direction).

    Parameters
    ----------
    dim : int
        Dimension.
    rng : Generator or int
        Initialization seed (``u`` and ``w`` are ``N(0, 0.1^2)``).

    Notes
    -----
    :meth:`~generativeaikit.flows.core.base.Flow.forward` finds ``a = w^T z`` by 80 steps of
    bisection on NumPy values and then evaluates ``z = x - u_hat tanh(a + b)``; the root
    is a constant in the backward pass, so train planar flows variationally, through
    :meth:`~generativeaikit.flows.core.base.Flow.inverse`.

    Examples
    --------
    >>> f = PlanarFlow(2, rng=0)
    >>> z = np.random.default_rng(1).normal(size=(4, 2))
    >>> bool(np.allclose(f.forward(f.inverse(z)).data, z))
    True
    """

    def __init__(self, dim: int, rng: np.random.Generator | int = DEFAULT_SEED) -> None:
        super().__init__()
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.dim = dim
        self.u = nn.Tensor(gen.normal(0, 0.1, size=dim), requires_grad=True)
        self.w = nn.Tensor(gen.normal(0, 0.1, size=dim), requires_grad=True)
        self.b = nn.Tensor(np.zeros(1), requires_grad=True)

    def u_hat(self) -> nn.Tensor:
        """The constrained direction ``u_hat``, with ``w^T u_hat >= -1`` so the layer is invertible.

        Returns
        -------
        Tensor
            ``(d,)`` vector ``u_hat``, differentiable in ``u`` and ``w``.
        """
        wu = (self.w * self.u).sum()
        m = nn.log(1.0 + nn.exp(wu)) - 1.0
        return self.u + self.w * ((m - wu) / ((self.w * self.w).sum() + 1e-12))

    def _apply(self, z: nn.Tensor, uh: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        h = nn.tanh((z * self.w).sum(axis=1) + self.b)
        psi_u = (1.0 - h * h) * (self.w * uh).sum()
        return z + nn.reshape(h, (-1, 1)) * uh, nn.log((1.0 + psi_u) ** 2) * 0.5

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Bend the base points along ``u_hat``: the closed-form direction.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` values of ``log |1 + u_hat^T psi(z)|``, in nats.
        """
        return self._apply(z, self.u_hat())

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Recover the base points by bisection on ``w^T z``.

        The root is a constant in the backward pass, so gradients are incomplete: do not
        train through this direction.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` values of ``-log |1 + u_hat^T psi(z)|``, in nats.
        """
        uh = self.u_hat()
        w, b, wu = self.w.data, float(self.b.data[0]), float((self.w.data * uh.data).sum())
        target = x.data @ w
        lo, hi = target - abs(wu) - 1.0, target + abs(wu) + 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            below = mid + wu * np.tanh(mid + b) < target
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        a = nn.Tensor(0.5 * (lo + hi))
        z = x - nn.reshape(nn.tanh(a + self.b), (-1, 1)) * uh
        _, ld = self._apply(z, uh)
        return z, ld * -1.0
