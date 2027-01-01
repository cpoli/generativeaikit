"""A tanh MLP with an analytic input Jacobian.

The engine has no double backward, so a loss that contains ``tr(df/dx)`` (a continuous
flow's log-density, an invertible residual network's log-determinant) cannot get it
from autodiff. For a tanh MLP the Jacobian is a product of weight matrices and
diagonal ``1 - h^2`` factors, built here from ordinary tensor operations, so the trace,
the Jacobian-vector product and every power series stay differentiable in the weights.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["TanhMLP"]

Time = float | npt.ArrayLike | None
"""A scalar time, one time per row, or ``None`` (``t = 0``)."""


class TanhMLP(nn.Module):
    """``f(x) = W_L tanh(... tanh(W_1 [x, t] + b_1) ...) + b_L`` with Jacobians in closed form.

    Parameters
    ----------
    sizes : sequence of int
        Widths from the input dimension ``d`` to the output dimension, for example
        ``[2, 64, 64, 2]``. The time input, if any, is extra.
    time : bool
        Append ``t`` (a scalar or one value per row) to the input: a time-dependent
        vector field.
    scale : float
        Multiply the last layer's initial weights, so a flow starts near identity.
    lipschitz : float or None
        If set, divide each weight matrix by ``max(1, sigma / lipschitz)``, where
        ``sigma`` is its exact largest singular value (treated as a constant in the
        backward pass). The map is then at most ``lipschitz``-Lipschitz in ``x``.
    rng : Generator or int
        Initialization seed.

    Raises
    ------
    ValueError
        Fewer than two sizes.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> f = TanhMLP([2, 8, 2], rng=0)
    >>> f(nn.Tensor(np.zeros((3, 2)))).shape
    (3, 2)
    """

    def __init__(
        self,
        sizes: Sequence[int],
        time: bool = False,
        scale: float = 1.0,
        lipschitz: float | None = None,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("sizes must hold at least an input and an output width")
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        widths = [sizes[0] + int(time), *sizes[1:]]
        self.layers = [
            nn.Linear(a, b, rng=gen) for a, b in zip(widths[:-1], widths[1:], strict=True)
        ]
        self.layers[-1].weight.data[...] *= scale
        self.time = time
        self.lipschitz = lipschitz
        self.in_dim = sizes[0]

    def weights(self) -> list[nn.Tensor]:
        """The weight matrices of the forward pass, rescaled when ``lipschitz`` is set.

        Returns
        -------
        list of Tensor
            One ``(in, out)`` matrix per layer, from the input to the output.
        """
        out = []
        for layer in self.layers:
            W = layer.weight
            if self.lipschitz is not None:
                sigma = float(np.linalg.norm(W.data, 2))
                W = W * (1.0 / max(1.0, sigma / self.lipschitz))
            out.append(W)
        return out

    def _hidden(self, x: nn.Tensor, t: Time) -> tuple[list[nn.Tensor], nn.Tensor]:
        if self.time:
            tv = np.asarray(0.0 if t is None else t, dtype=np.float64).reshape(-1, 1)
            tt = nn.Tensor(np.broadcast_to(tv, (x.shape[0], 1)).copy())
            x = nn.concat([x, tt], axis=1)
        Ws = self.weights()
        derivs = []
        h = x
        for W, layer in zip(Ws[:-1], self.layers[:-1], strict=True):
            h = nn.tanh(h @ W + layer.bias)
            derivs.append(1.0 - h * h)
        out = h @ Ws[-1] + self.layers[-1].bias
        return derivs, out

    def forward(self, x: nn.Tensor, t: Time = None) -> nn.Tensor:
        """Evaluate the network ``f(x, t)`` at each row.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` inputs.
        t : float or array_like or None
            One time for all rows or ``(n,)`` times; ``None`` means ``t = 0``. Ignored unless the
            network has a time input.

        Returns
        -------
        Tensor
            ``(n, out)`` outputs.
        """
        return self._hidden(x, t)[1]

    def jacobian(self, x: nn.Tensor, t: Time = None) -> nn.Tensor:
        """The Jacobian of the outputs with respect to ``x`` (not ``t``) at each row.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` inputs.
        t : float or array_like or None
            One time for all rows or ``(n,)`` times; ``None`` means ``t = 0``. Ignored unless the
            network has a time input.

        Returns
        -------
        Tensor
            ``(n, out, d)`` Jacobians with entries ``J[k, i, j] = d f_i / d x_j``,
            differentiable in the weights.
        """
        derivs, _ = self._hidden(x, t)
        Ws = self.weights()
        R = nn.getitem(Ws[0], slice(0, self.in_dim))  # (d, H1): row form, R[j, i]
        R = nn.reshape(R, (1, *R.shape)) * nn.reshape(derivs[0], (x.shape[0], 1, -1))
        for W, d in zip(Ws[1:-1], derivs[1:], strict=True):
            R = (R @ W) * nn.reshape(d, (x.shape[0], 1, -1))
        R = R @ Ws[-1]  # (n, d, out) with R[k, j, i] = d f_i / d x_j
        return nn.transpose(R, (0, 2, 1))

    def jvp(self, x: nn.Tensor, v: nn.Tensor, t: Time = None) -> nn.Tensor:
        """The Jacobian-vector product ``J(x) v`` at each row, without forming ``J``.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` inputs.
        v : Tensor
            ``(n, d)`` directions, one per row.
        t : float or array_like or None
            One time for all rows or ``(n,)`` times; ``None`` means ``t = 0``. Ignored unless the
            network has a time input.

        Returns
        -------
        Tensor
            ``(n, out)`` products ``J(x) v``.
        """
        derivs, _ = self._hidden(x, t)
        Ws = self.weights()
        u = (v @ nn.getitem(Ws[0], slice(0, self.in_dim))) * derivs[0]
        for W, d in zip(Ws[1:-1], derivs[1:], strict=True):
            u = (u @ W) * d
        return u @ Ws[-1]

    def trace(self, x: nn.Tensor, t: Time = None) -> nn.Tensor:
        """The exact divergence ``tr(df/dx)`` at each row.

        Only for networks with as many outputs as inputs.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` inputs.
        t : float or array_like or None
            One time for all rows or ``(n,)`` times; ``None`` means ``t = 0``. Ignored unless the
            network has a time input.

        Returns
        -------
        Tensor
            ``(n,)`` traces.
        """
        J = self.jacobian(x, t)
        idx = np.arange(self.in_dim)
        return nn.getitem(J, (slice(None), idx, idx)).sum(axis=1)
