"""Glow (Kingma and Dhariwal 2018): activation normalization and invertible 1x1 convolutions.

A Glow step is ActNorm, an invertible linear map across channels, and an affine
coupling. ActNorm is a per-channel affine map initialized from the first batch so
its output has zero mean and unit variance. The ``1 x 1`` convolution is, for 2D
points, a learned ``d x d`` matrix that generalizes the fixed permutation between
couplings; written as ``W = P L (U + diag(s))`` its log-determinant is
``sum log |s|``, ``O(d)`` instead of ``O(d^3)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow, as_tensor
from generativeaikit.flows.systems.coupling import AffineCoupling, Permute

__all__ = ["ActNorm", "InvertibleLinear", "glow_stack", "lu_decompose"]

Array = npt.NDArray[np.float64]


class ActNorm(Flow):
    """``z = (x + bias) exp(log_scale)`` with data-dependent initialization.

    Parameters
    ----------
    dim : int
        Number of channels.

    Examples
    --------
    >>> f = ActNorm(2)
    >>> x = np.random.default_rng(0).normal(3.0, 2.0, size=(500, 2))
    >>> f.initialize(x)
    >>> z = f.forward(x).data
    >>> bool(np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1))
    True
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.bias = nn.Tensor(np.zeros(dim), requires_grad=True)
        self.log_scale = nn.Tensor(np.zeros(dim), requires_grad=True)

    def initialize(self, x: nn.Tensor | npt.ArrayLike) -> None:
        """Set ``bias = -mean(x)`` and ``log_scale = -log std(x)`` per channel, in place.

        Parameters
        ----------
        x : array_like or Tensor
            ``(n, d)`` batch, usually the first one seen in training.
        """
        X = as_tensor(x).data
        self.bias.data[...] = -X.mean(axis=0)
        self.log_scale.data[...] = -np.log(X.std(axis=0) + 1e-6)

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Shift and scale each channel.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` copies of ``sum log_scale``, in nats: the same for every row.
        """
        ld = self.log_scale.sum() + nn.Tensor(np.zeros(x.shape[0]))
        return (x + self.bias) * nn.exp(self.log_scale), ld

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Undo the scaling and the shift of each channel.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` copies of ``-sum log_scale``, in nats: the same for every row.
        """
        ld = self.log_scale.sum() * -1.0 + nn.Tensor(np.zeros(z.shape[0]))
        return z * nn.exp(self.log_scale * -1.0) - self.bias, ld


def lu_decompose(A: npt.ArrayLike) -> tuple[Array, Array, Array]:
    """``A = P L U`` by Gaussian elimination with partial pivoting.

    Parameters
    ----------
    A : array_like
        ``(d, d)`` invertible matrix.

    Returns
    -------
    P : numpy.ndarray
        ``(d, d)`` permutation matrix.
    L : numpy.ndarray
        ``(d, d)`` lower triangular matrix with ones on the diagonal.
    U : numpy.ndarray
        ``(d, d)`` upper triangular matrix.

    Examples
    --------
    >>> A = np.array([[0.0, 1.0], [2.0, 3.0]])
    >>> P, L, U = lu_decompose(A)
    >>> bool(np.allclose(P @ L @ U, A))
    True
    """
    U = np.array(A, dtype=np.float64)
    n = len(U)
    perm, L = np.arange(n), np.eye(n)
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        U[[k, p]], perm[[k, p]] = U[[p, k]], perm[[p, k]]
        L[[k, p], :k] = L[[p, k], :k]
        L[k + 1 :, k] = U[k + 1 :, k] / U[k, k]
        U[k + 1 :] -= L[k + 1 :, k : k + 1] * U[k]
    P = np.zeros((n, n))
    P[perm, np.arange(n)] = 1.0
    return P, L, np.triu(U)


class InvertibleLinear(Flow):
    """Glow's invertible ``1 x 1`` convolution ``z = x W`` with ``W = P L (U + diag(s))``.

    ``P`` is fixed; ``L`` (strictly lower), ``U`` (strictly upper) and ``log |s|`` are
    learned, the sign of ``s`` is fixed. ``W`` starts as a random rotation.

    Parameters
    ----------
    dim : int
        Number of channels.
    rng : Generator or int
        Seed of the initial rotation.

    Notes
    -----
    The inverse uses :func:`numpy.linalg.inv` on ``W`` and is a constant in the
    backward pass; it is only needed for sampling.

    Examples
    --------
    >>> f = InvertibleLinear(2, rng=0)
    >>> x = np.random.default_rng(1).normal(size=(3, 2))
    >>> bool(np.allclose(f.inverse(f.forward(x)).data, x))
    True
    """

    def __init__(self, dim: int, rng: np.random.Generator | int = DEFAULT_SEED) -> None:
        super().__init__()
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.dim = dim
        q = np.linalg.qr(gen.normal(size=(dim, dim)))[0]
        P, L, U = lu_decompose(q)
        s = np.diag(U)
        self.P, self.sign = P, np.sign(s)
        self.lower_mask = np.tril(np.ones((dim, dim)), -1)
        self.upper_mask = np.triu(np.ones((dim, dim)), 1)
        self.L = nn.Tensor(L * self.lower_mask, requires_grad=True)
        self.U = nn.Tensor(U * self.upper_mask, requires_grad=True)
        self.log_s = nn.Tensor(np.log(np.abs(s)), requires_grad=True)

    def weight(self) -> nn.Tensor:
        """Assemble the current matrix ``W = P L (U + diag(s))`` from its factors.

        Returns
        -------
        Tensor
            ``(d, d)`` matrix, differentiable in ``L``, ``U`` and ``log_s``.
        """
        L = self.L * self.lower_mask + np.eye(self.dim)
        U = self.U * self.upper_mask + nn.exp(self.log_s) * self.sign * np.eye(self.dim)
        return nn.Tensor(self.P) @ (L @ U)

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Multiply each row by ``W``.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` copies of ``sum log |s|``, in nats: the same for every row.
        """
        return x @ self.weight(), self.log_s.sum() + nn.Tensor(np.zeros(x.shape[0]))

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Multiply each row by the inverse of ``W``.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` copies of ``-sum log |s|``, in nats: the same for every row.
        """
        W_inv = nn.Tensor(np.linalg.inv(self.weight().data))
        return z @ W_inv, self.log_s.sum() * -1.0 + nn.Tensor(np.zeros(z.shape[0]))


def glow_stack(
    dim: int,
    steps: int,
    mixing: str = "lu",
    hidden: Sequence[int] = (32, 32),
    seed: int = DEFAULT_SEED,
) -> list[Flow]:
    """``steps`` Glow steps ``[ActNorm, mixing, AffineCoupling]``.

    Parameters
    ----------
    dim : int
        Dimension, at least 2.
    steps : int
        Number of steps.
    mixing : {"lu", "permute"}
        A learned :class:`InvertibleLinear`, or RealNVP's fixed reversal.
    hidden : sequence of int
        Coupling conditioner widths.
    seed : int
        Initialization seed.

    Returns
    -------
    list of Flow
        The ``3 * steps`` layers in forward order, ready for
        :class:`~generativeaikit.flows.core.base.FlowSequence`. The ActNorm layers start as
        the identity: call :meth:`ActNorm.initialize` for the data-dependent start.

    Raises
    ------
    ValueError
        An unknown ``mixing``.

    Examples
    --------
    >>> [type(f).__name__ for f in glow_stack(2, 1)]
    ['ActNorm', 'InvertibleLinear', 'AffineCoupling']
    """
    if mixing not in ("lu", "permute"):
        raise ValueError(f"mixing must be 'lu' or 'permute', not {mixing!r}")
    gen = np.random.default_rng(seed)
    out: list[Flow] = []
    for _ in range(steps):
        mix: Flow = InvertibleLinear(dim, rng=gen) if mixing == "lu" else Permute(range(dim)[::-1])
        out += [ActNorm(dim), mix, AffineCoupling(dim, hidden, rng=gen)]
    return out
