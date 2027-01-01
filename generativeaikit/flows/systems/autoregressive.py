"""Autoregressive models and flows: MADE (Germain et al. 2015), IAF (Kingma et al. 2016)
and MAF (Papamakarios, Pavlakou and Murray 2017).

MADE turns one MLP into an autoregressive model by masking weights: each unit gets a
degree, and a connection survives only from lower to higher degrees, so output ``i``
depends on inputs ``< i`` alone and one pass yields every conditional. As a flow,
``z_i = (x_i - mu_i(x_<i)) exp(-alpha_i(x_<i))`` has a triangular Jacobian with
``log_det = -sum alpha``. MAF uses that direction, so densities take one pass and
sampling ``d`` sequential passes; IAF swaps the roles, conditioning on ``z``, so
sampling takes one pass and densities ``d``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow

__all__ = ["IAF", "MADE", "MAF", "MaskedLinear", "made_masks"]

Mask = npt.NDArray[np.float64]


def made_masks(dim: int, hidden: Sequence[int], outputs_per_dim: int = 1) -> list[Mask]:
    """MADE's connectivity masks for widths ``[dim, *hidden, outputs_per_dim * dim]``.

    Inputs have degrees ``1..d``, hidden units cycle through ``1..d - 1`` and the
    outputs of coordinate ``i`` have degree ``i``. Hidden masks allow ``m_in <= m_out``
    and the output mask ``m_in < m_out``. Output ``j`` belongs to coordinate
    ``j % dim``.

    Parameters
    ----------
    dim : int
        Number of variables ``d``.
    hidden : sequence of int
        Hidden widths.
    outputs_per_dim : int
        Outputs per variable.

    Returns
    -------
    list of numpy.ndarray
        One ``(in, out)`` mask of zeros and ones per weight matrix, from the input layer
        to the output layer.

    Examples
    --------
    >>> [m.astype(int).tolist() for m in made_masks(2, [2])]
    [[[1, 1], [0, 0]], [[0, 1], [0, 1]]]
    """
    degrees = [np.arange(1, dim + 1)]
    for h in hidden:
        degrees.append(np.arange(h) % max(dim - 1, 1) + 1)
    out = np.tile(np.arange(1, dim + 1), outputs_per_dim)
    masks = [
        (a[:, None] <= b[None, :]).astype(np.float64)
        for a, b in zip(degrees, degrees[1:], strict=False)
    ]
    masks.append((degrees[-1][:, None] < out[None, :]).astype(np.float64))
    return masks


class MaskedLinear(nn.Module):
    """``y = x (W * M) + b`` with a fixed binary mask ``M`` (stored as an array, not a parameter).

    Parameters
    ----------
    mask : array_like
        Binary ``(in, out)`` mask.
    rng : Generator or int
        Initialization seed or generator.

    Examples
    --------
    >>> layer = MaskedLinear(np.zeros((2, 3)), rng=0)
    >>> layer(nn.Tensor(np.ones((1, 2)))).data.tolist()
    [[0.0, 0.0, 0.0]]
    """

    def __init__(self, mask: npt.ArrayLike, rng: np.random.Generator | int = DEFAULT_SEED) -> None:
        super().__init__()
        self.mask = np.asarray(mask, dtype=np.float64)
        rows, cols = self.mask.shape
        self.inner = nn.Linear(rows, cols, rng=rng)

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Apply the masked weights and the bias to each row.

        Parameters
        ----------
        x : Tensor
            ``(n, in)`` inputs.

        Returns
        -------
        Tensor
            ``(n, out)`` outputs.
        """
        return x @ (self.inner.weight * self.mask) + self.inner.bias


class MADE(nn.Module):
    """A masked tanh MLP whose output block ``k`` at coordinate ``i`` sees only ``x_<i``.

    Parameters
    ----------
    dim : int
        Number of variables.
    hidden : sequence of int
        Hidden widths.
    outputs_per_dim : int
        Outputs per variable; ``forward`` returns ``(n, outputs_per_dim, dim)``.
    scale : float
        Multiplies the last layer's initial weights.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> made = MADE(8, [32], rng=0)
    >>> codes = (np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1
    >>> round(float(np.exp(made.log_prob_binary(codes).data).sum()), 10)
    1.0
    """

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        outputs_per_dim: int = 1,
        scale: float = 1.0,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.dim = dim
        self.outputs_per_dim = outputs_per_dim
        self.layers = [MaskedLinear(m, rng=gen) for m in made_masks(dim, hidden, outputs_per_dim)]
        self.layers[-1].inner.weight.data[...] *= scale

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Compute the outputs of every conditional in one pass.

        Parameters
        ----------
        x : Tensor
            ``(n, dim)`` inputs.

        Returns
        -------
        Tensor
            ``(n, outputs_per_dim, dim)`` outputs; those of coordinate ``i`` depend only on
            the inputs before ``i``.
        """
        h = x
        for layer in self.layers[:-1]:
            h = nn.tanh(layer(h))
        out = self.layers[-1](h)
        return nn.reshape(out, (x.shape[0], self.outputs_per_dim, self.dim))

    def log_prob_binary(self, bits: npt.ArrayLike) -> nn.Tensor:
        """The exact log-probability of binary rows, one Bernoulli per variable.

        Each output is the logit of its bit given the bits before it:
        ``log p(b) = sum_i log Bernoulli(b_i; sigmoid(logit_i(b_<i)))``. The model needs
        ``outputs_per_dim=1``.

        Parameters
        ----------
        bits : array_like
            ``(n, dim)`` zeros and ones.

        Returns
        -------
        Tensor
            ``(n,)`` log-probabilities, in nats.
        """
        b = nn.Tensor(np.asarray(bits, dtype=np.float64))
        logits = nn.reshape(self(b), (b.shape[0], self.dim))
        # log sigmoid(l) = -log(1 + e^-l), log(1 - sigmoid(l)) = -log(1 + e^l)
        signed = logits * (b * 2.0 - 1.0)
        return (nn.log(1.0 + nn.exp(signed * -1.0)) * -1.0).sum(axis=1)


class _Autoregressive(Flow):
    """``y_i = x_i exp(alpha_i(c_<i)) + mu_i(c_<i)`` with ``c`` the conditioning side."""

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int],
        scale_bound: float,
        rng: np.random.Generator | int,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.made = MADE(dim, hidden, outputs_per_dim=2, scale=0.1, rng=rng)
        self.scale_bound = scale_bound

    def _params(self, c: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        out = self.made(c)
        mu = nn.getitem(out, (slice(None), 0))
        alpha = nn.tanh(nn.getitem(out, (slice(None), 1))) * self.scale_bound
        return mu, alpha

    def _normalize(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Parallel: condition on ``x``, return ``z = (x - mu) e^-alpha`` and ``-sum alpha``."""
        mu, alpha = self._params(x)
        return (x - mu) * nn.exp(alpha * -1.0), alpha.sum(axis=1) * -1.0

    def _denormalize(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Sequential: build ``x`` coordinate by coordinate, return ``x`` and ``sum alpha``."""
        n = z.shape[0]
        cols: list[nn.Tensor] = []
        for i in range(self.dim):
            pad = nn.Tensor(np.zeros((n, self.dim - i)))
            mu, alpha = self._params(nn.concat([*cols, pad], axis=1) if cols else pad)
            zi = nn.getitem(z, (slice(None), slice(i, i + 1)))
            mi = nn.getitem(mu, (slice(None), slice(i, i + 1)))
            ai = nn.getitem(alpha, (slice(None), slice(i, i + 1)))
            cols.append(zi * nn.exp(ai) + mi)
        x = nn.concat(cols, axis=1)
        return x, self._params(x)[1].sum(axis=1)


class MAF(_Autoregressive):
    """Masked autoregressive flow: ``z_i = (x_i - mu_i(x_<i)) exp(-alpha_i(x_<i))``.

    One MADE pass evaluates the density; sampling
    (:meth:`~generativeaikit.flows.core.base.Flow.inverse`) takes ``d`` passes.
    ``alpha = c tanh(raw)`` is bounded by ``scale_bound``.

    Parameters
    ----------
    dim : int
        Number of variables.
    hidden : sequence of int
        Hidden widths of the MADE conditioner.
    scale_bound : float
        Bound ``c`` on the log-scale ``alpha``.
    rng : Generator or int
        Initialization seed or generator.

    Examples
    --------
    >>> f = MAF(2, rng=0)
    >>> x = np.random.default_rng(1).normal(size=(3, 2))
    >>> bool(np.allclose(f.inverse(f.forward(x)).data, x))
    True
    """

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        scale_bound: float = 2.0,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__(dim, hidden, scale_bound, rng)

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
            ``(n,)`` values of ``-sum_i alpha_i``, in nats.
        """
        return self._normalize(x)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Generate data one coordinate at a time, in ``d`` sequential MADE passes.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` values of ``sum_i alpha_i``, in nats.
        """
        return self._denormalize(z)


class IAF(_Autoregressive):
    """Inverse autoregressive flow: ``x_i = z_i exp(alpha_i(z_<i)) + mu_i(z_<i)``.

    One MADE pass samples (:meth:`~generativeaikit.flows.core.base.Flow.inverse`) and gives the
    sample's density, which is what variational inference needs; evaluating the density
    of an arbitrary ``x`` (:meth:`~generativeaikit.flows.core.base.Flow.forward`) takes ``d``
    passes.

    Parameters
    ----------
    dim : int
        Number of variables.
    hidden : sequence of int
        Hidden widths of the MADE conditioner.
    scale_bound : float
        Bound ``c`` on the log-scale ``alpha``.
    rng : Generator or int
        Initialization seed or generator.

    Examples
    --------
    >>> f = IAF(2, rng=0)
    >>> z = np.random.default_rng(1).normal(size=(3, 2))
    >>> bool(np.allclose(f.forward(f.inverse(z)).data, z))
    True
    """

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        scale_bound: float = 2.0,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__(dim, hidden, scale_bound, rng)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Generate data in one MADE pass.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` values of ``sum_i alpha_i``, in nats.
        """
        mu, alpha = self._params(z)
        return z * nn.exp(alpha) + mu, alpha.sum(axis=1)

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Normalize data one coordinate at a time, in ``d`` sequential MADE passes.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` values of ``-sum_i alpha_i``, in nats.
        """
        n = x.shape[0]
        cols: list[nn.Tensor] = []
        for i in range(self.dim):
            pad = nn.Tensor(np.zeros((n, self.dim - i)))
            mu, alpha = self._params(nn.concat([*cols, pad], axis=1) if cols else pad)
            xi = nn.getitem(x, (slice(None), slice(i, i + 1)))
            mi = nn.getitem(mu, (slice(None), slice(i, i + 1)))
            ai = nn.getitem(alpha, (slice(None), slice(i, i + 1)))
            cols.append((xi - mi) * nn.exp(ai * -1.0))
        z = nn.concat(cols, axis=1)
        return z, self._params(z)[1].sum(axis=1) * -1.0
