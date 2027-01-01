"""Neural autoregressive flows (Huang, Krueger, Lacoste and Courville 2018).

An autoregressive flow may use any increasing function of ``x_i``, not only the affine one
of MAF. The deep sigmoidal flow takes a small network that is increasing by construction,

``y = logit( sum_j w_j sigmoid(a_j x + b_j) )``, with ``a_j > 0``, ``w_j > 0`` and
``sum_j w_j = 1``,

whose ``3K`` numbers per coordinate come from a masked network reading ``x_<i``. A sum of
sigmoids can have many steep steps, so one layer produces multimodal conditionals, and with
enough units it approximates any continuous density. The price is the inverse, which has no
closed form and is found here by bisection.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow
from generativeaikit.flows.systems.autoregressive import MADE

__all__ = ["NAF", "sigmoidal_flow", "sigmoidal_flow_inverse"]

MIN_SLOPE = 1e-3
"""Smallest slope ``a_j``, which keeps the map strictly increasing."""


def sigmoidal_flow(x: nn.Tensor, params: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
    """Apply the increasing map ``logit(sum_j w_j sigmoid(a_j x + b_j))`` to each entry.

    Computed in log space, so it stays finite far into both tails.

    Parameters
    ----------
    x : Tensor
        ``(n, m)`` inputs.
    params : Tensor
        ``(n, m, 3K)`` unconstrained numbers: ``K`` slopes (through a softplus), ``K`` shifts
        ``b_j`` and ``K`` logits of the weights ``w_j``.

    Returns
    -------
    y : Tensor
        ``(n, m)`` outputs.
    log_slope : Tensor
        ``(n, m)`` values of ``log dy/dx``, in nats.

    Examples
    --------
    >>> x = nn.Tensor(np.array([[-1.0, 0.0, 1.0]]))
    >>> p = nn.Tensor(np.zeros((1, 3, 3)))  # one unit: y = softplus(0) x
    >>> y, log_slope = sigmoidal_flow(x, p)
    >>> bool(np.allclose(y.data, x.data * (np.log(2) + MIN_SLOPE)))
    True
    """
    K = params.shape[-1] // 3
    a = nn.softplus(nn.getitem(params, (..., slice(0, K)))) + MIN_SLOPE
    b = nn.getitem(params, (..., slice(K, 2 * K)))
    log_w = nn.log_softmax(nn.getitem(params, (..., slice(2 * K, 3 * K))), axis=-1)
    u = nn.reshape(x, (*x.shape, 1)) * a + b
    log_s, log_1ms = nn.softplus(u * -1.0) * -1.0, nn.softplus(u) * -1.0
    log_p = nn.logsumexp(log_w + log_s, axis=-1)
    log_1mp = nn.logsumexp(log_w + log_1ms, axis=-1)
    log_dp = nn.logsumexp(log_w + nn.log(a) + log_s + log_1ms, axis=-1)
    return log_p - log_1mp, log_dp - log_p - log_1mp


def sigmoidal_flow_inverse(
    y: nn.Tensor, params: nn.Tensor, bound: float = 50.0, iterations: int = 60
) -> nn.Tensor:
    """Solve ``sigmoidal_flow(x, params) = y`` for ``x`` by bisection.

    Parameters
    ----------
    y : Tensor
        ``(n, m)`` outputs to invert.
    params : Tensor
        ``(n, m, 3K)`` parameters, as in :func:`sigmoidal_flow`.
    bound : float
        The solution is searched in ``[-bound, bound]``.
    iterations : int
        Number of halvings; the error is at most ``bound / 2**iterations``.

    Returns
    -------
    Tensor
        ``(n, m)`` inputs, as constants: no gradient flows through the search.

    Examples
    --------
    >>> gen = np.random.default_rng(0)
    >>> x, p = nn.Tensor(gen.normal(size=(4, 2))), nn.Tensor(gen.normal(size=(4, 2, 12)))
    >>> y, _ = sigmoidal_flow(x, p)
    >>> bool(np.allclose(sigmoidal_flow_inverse(y, p).data, x.data))
    True
    """
    lo, hi = np.full(y.shape, -bound), np.full(y.shape, bound)
    with nn.no_grad():
        for _ in range(iterations):
            mid = (lo + hi) / 2
            below = sigmoidal_flow(nn.Tensor(mid), params)[0].data < y.data
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return nn.Tensor((lo + hi) / 2)


class NAF(Flow):
    """A neural autoregressive flow: one increasing sigmoid network per coordinate.

    ``z_i = sigmoidal_flow(x_i; params_i(x_<i))``, with the parameters of every coordinate
    from one pass of a :class:`~generativeaikit.flows.systems.autoregressive.MADE`.

    Parameters
    ----------
    dim : int
        Number of variables; 1 gives a flow with free, unconditional parameters.
    hidden : sequence of int
        Hidden widths of the MADE conditioner.
    units : int
        Sigmoids ``K`` per coordinate. One unit is an affine flow.
    rng : Generator or int
        Initialization seed or generator.

    Raises
    ------
    ValueError
        ``units`` below 1.

    References
    ----------
    Huang, C.-W., Krueger, D., Lacoste, A. and Courville, A. (2018). Neural autoregressive
    flows. ICML, PMLR 80, 2078-2087.

    Examples
    --------
    >>> f = NAF(2, hidden=[16], units=4, rng=0)
    >>> x = np.random.default_rng(1).normal(size=(3, 2))
    >>> bool(np.allclose(f.inverse(f.forward(x)).data, x))
    True
    """

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        units: int = 8,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if units < 1:
            raise ValueError(f"units must be at least 1, not {units}")
        self.dim, self.units = dim, units
        self.made = MADE(dim, hidden, outputs_per_dim=3 * units, scale=0.1, rng=rng)
        # start from unit slopes and shifts spread over the data, so the units differ
        last = self.made.layers[-1].inner.bias
        assert last is not None
        bias = last.data.reshape(3 * units, dim)
        bias[:units] = np.log(np.e - 1)
        bias[units : 2 * units] = np.linspace(-2, 2, units)[:, None] if units > 1 else 0.0
        bias[2 * units :] = 0.0

    def _params(self, x: nn.Tensor) -> nn.Tensor:
        return nn.transpose(self.made(x), (0, 2, 1))

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Normalize data in one MADE pass.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` sums over the coordinates of ``log dz_i/dx_i``, in nats.
        """
        z, log_slope = sigmoidal_flow(x, self._params(x))
        return z, log_slope.sum(axis=1)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Generate data one coordinate at a time, each by bisection.

        The points are constants in the backward pass; the log-determinant stays
        differentiable in the parameters.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points, searched in ``[-50, 50]``.
        log_det : Tensor
            ``(n,)`` sums over the coordinates of ``log dx_i/dz_i``, in nats.
        """
        x = np.zeros(z.shape)
        with nn.no_grad():
            for i in range(self.dim):
                x[:, i] = sigmoidal_flow_inverse(z, self._params(nn.Tensor(x))).data[:, i]
        xt = nn.Tensor(x)
        return xt, self.forward_and_log_det(xt)[1] * -1.0
