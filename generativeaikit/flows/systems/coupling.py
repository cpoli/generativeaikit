"""Coupling layers: NICE's additive coupling (Dinh, Krueger and Bengio 2014) and RealNVP's
affine coupling (Dinh, Sohl-Dickstein and Bengio 2016).

A coupling layer splits ``x`` into ``(x_a, x_b)``, passes ``x_a`` through unchanged and
transforms ``x_b`` elementwise with parameters computed from ``x_a``. The Jacobian is
triangular, so its log-determinant is a sum over ``x_b``, and the inverse needs only
one evaluation of the conditioner network, however complicated it is.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow
from generativeaikit.flows.systems.networks import TanhMLP

__all__ = ["AdditiveCoupling", "AffineCoupling", "Permute", "Scaling", "coupling_stack"]


def _split(dim: int, parity: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    first, second = np.arange(dim // 2), np.arange(dim // 2, dim)
    return (first, second) if parity % 2 == 0 else (second, first)


class _Coupling(Flow):
    """Shared split, conditioner and reassembly; subclasses define the elementwise map."""

    outputs_per_dim = 1

    def __init__(
        self, dim: int, hidden: Sequence[int], parity: int, rng: np.random.Generator | int
    ) -> None:
        super().__init__()
        if dim < 2:
            raise ValueError(f"a coupling layer needs dim >= 2, not {dim}")
        self.dim = dim
        self.keep, self.change = _split(dim, parity)
        self.order = np.argsort(np.concatenate([self.keep, self.change]))
        k = self.outputs_per_dim * len(self.change)
        self.net = TanhMLP([len(self.keep), *hidden, k], scale=0.1, rng=rng)

    def _parts(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        xa = nn.getitem(x, (slice(None), self.keep))
        xb = nn.getitem(x, (slice(None), self.change))
        return xa, xb, self.net(xa)

    def _join(self, xa: nn.Tensor, yb: nn.Tensor) -> nn.Tensor:
        return nn.getitem(nn.concat([xa, yb], axis=1), (slice(None), self.order))


class AdditiveCoupling(_Coupling):
    """NICE's additive coupling ``y_b = x_b + m(x_a)``: volume preserving, ``log_det = 0``.

    Parameters
    ----------
    dim : int
        Dimension, at least 2.
    hidden : sequence of int
        Hidden widths of the tanh conditioner ``m``.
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
    >>> f = AdditiveCoupling(2, rng=0)
    >>> f.log_det(np.ones((2, 2))).data.tolist()
    [0.0, 0.0]
    """

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        parity: int = 0,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__(dim, hidden, parity, rng)

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Shift one half of the coordinates by a function of the other half.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` zeros: a shift preserves volume.
        """
        xa, xb, m = self._parts(x)
        return self._join(xa, xb + m), nn.Tensor(np.zeros(x.shape[0]))

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Undo the shift, with one evaluation of the conditioner.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` zeros: a shift preserves volume.
        """
        za, zb, m = self._parts(z)
        return self._join(za, zb - m), nn.Tensor(np.zeros(z.shape[0]))


class AffineCoupling(_Coupling):
    """RealNVP's affine coupling ``y_b = x_b exp(s(x_a)) + t(x_a)``.

    The log-scale is bounded, ``s = c tanh(raw)``, for stable training; the
    log-determinant is ``sum s``.

    Parameters
    ----------
    dim : int
        Dimension, at least 2.
    hidden : sequence of int
        Hidden widths of the tanh conditioner computing ``(s, t)``.
    parity : int
        0 keeps the first half fixed, 1 the second half.
    scale_bound : float
        The bound ``c`` on ``|s|``.
    rng : Generator or int
        Initialization seed.

    Raises
    ------
    ValueError
        ``dim < 2``.

    Examples
    --------
    >>> f = AffineCoupling(2, rng=0)
    >>> x = np.random.default_rng(1).normal(size=(3, 2))
    >>> bool(np.allclose(f.inverse(f.forward(x)).data, x))
    True
    """

    outputs_per_dim = 2

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        parity: int = 0,
        scale_bound: float = 2.0,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__(dim, hidden, parity, rng)
        self.scale_bound = scale_bound

    def _st(self, out: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        k = len(self.change)
        s = nn.tanh(nn.getitem(out, (slice(None), slice(0, k)))) * self.scale_bound
        return s, nn.getitem(out, (slice(None), slice(k, 2 * k)))

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Scale and shift one half of the coordinates by functions of the other half.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` sums of the log-scales ``s``, in nats.
        """
        xa, xb, out = self._parts(x)
        s, t = self._st(out)
        return self._join(xa, xb * nn.exp(s) + t), s.sum(axis=1)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Undo the shift and the scaling, with one evaluation of the conditioner.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` values of ``-sum s``, in nats.
        """
        za, zb, out = self._parts(z)
        s, t = self._st(out)
        return self._join(za, (zb - t) * nn.exp(-s)), -s.sum(axis=1)


class Scaling(Flow):
    """NICE's final diagonal scaling ``y = x exp(s)`` with learned ``s``.

    Parameters
    ----------
    dim : int
        Dimension.

    Examples
    --------
    >>> Scaling(2).log_det(np.ones((1, 2))).data.tolist()
    [0.0]
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.log_scale = nn.Tensor(np.zeros(dim), requires_grad=True)

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Multiply each coordinate by its own ``exp(s)``.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` copies of ``sum s``, in nats: the same for every row.
        """
        ld = self.log_scale.sum() + nn.Tensor(np.zeros(x.shape[0]))
        return x * nn.exp(self.log_scale), ld

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Divide each coordinate by its own ``exp(s)``.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` copies of ``-sum s``, in nats: the same for every row.
        """
        ld = self.log_scale.sum() * -1.0 + nn.Tensor(np.zeros(z.shape[0]))
        return z * nn.exp(-self.log_scale), ld


class Permute(Flow):
    """A fixed permutation of the coordinates (``log_det = 0``).

    Parameters
    ----------
    order : sequence of int
        ``y[:, i] = x[:, order[i]]``.

    Raises
    ------
    ValueError
        ``order`` is not a permutation of ``0, ..., d - 1``.

    Examples
    --------
    >>> Permute([1, 0]).forward(np.array([[1.0, 2.0]])).data.tolist()
    [[2.0, 1.0]]
    """

    def __init__(self, order: Sequence[int]) -> None:
        super().__init__()
        perm = np.asarray(order, dtype=np.int64)
        if sorted(perm.tolist()) != list(range(len(perm))):
            raise ValueError(f"order must be a permutation of 0..{len(perm) - 1}")
        self.dim = len(perm)
        self.perm = perm
        self.inv = np.argsort(perm)

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Reorder the coordinates of each row.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` zeros: a permutation preserves volume.
        """
        return nn.getitem(x, (slice(None), self.perm)), nn.Tensor(np.zeros(x.shape[0]))

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Put the coordinates of each row back in their original order.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` zeros: a permutation preserves volume.
        """
        return nn.getitem(z, (slice(None), self.inv)), nn.Tensor(np.zeros(z.shape[0]))


def coupling_stack(
    dim: int,
    layers: int,
    kind: str = "affine",
    hidden: Sequence[int] = (32, 32),
    seed: int = DEFAULT_SEED,
) -> list[Flow]:
    """``layers`` coupling layers of alternating parity (NICE adds a final :class:`Scaling`).

    Parameters
    ----------
    dim : int
        Dimension, at least 2.
    layers : int
        Number of coupling layers.
    kind : {"affine", "additive"}
        RealNVP or NICE couplings.
    hidden : sequence of int
        Conditioner hidden widths.
    seed : int
        Initialization seed.

    Returns
    -------
    list of Flow
        The layers in forward order, ready for
        :class:`~generativeaikit.flows.core.base.FlowSequence`.

    Raises
    ------
    ValueError
        An unknown ``kind``.

    Examples
    --------
    >>> [type(f).__name__ for f in coupling_stack(2, 2, kind="additive")]
    ['AdditiveCoupling', 'AdditiveCoupling', 'Scaling']
    """
    if kind not in ("affine", "additive"):
        raise ValueError(f"kind must be 'affine' or 'additive', not {kind!r}")
    gen = np.random.default_rng(seed)
    cls = AffineCoupling if kind == "affine" else AdditiveCoupling
    out: list[Flow] = [cls(dim, hidden, parity=i, rng=gen) for i in range(layers)]
    if kind == "additive":
        out.append(Scaling(dim))
    return out
