"""Invertible residual networks (Behrmann, Grathwohl, Chen, Duvenaud and Jacobsen 2019).

A residual block ``z = x + g(x)`` is invertible whenever ``g`` is a contraction
(Lipschitz constant ``c < 1``): the inverse is the Banach fixed point of
``x <- z - g(x)``, reached geometrically fast. Spectral normalization bounds ``c``.
The log-determinant is the power series
``log det(I + J) = sum_k (-1)^{k+1} tr(J^k) / k``, which converges because the
spectral radius of ``J`` is below one; it is truncated after ``terms`` terms.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow
from generativeaikit.flows.systems.networks import TanhMLP

__all__ = ["ResidualFlow", "power_series_log_det"]


def power_series_log_det(J: nn.Tensor, terms: int) -> nn.Tensor:
    """``sum_{k=1}^{terms} (-1)^{k+1} tr(J^k) / k`` for a batch of ``(n, d, d)`` matrices.

    Examples
    --------
    >>> J = nn.Tensor(np.array([[[0.5, 0.0], [0.0, 0.25]]]))
    >>> round(power_series_log_det(J, 60).item(), 8), round(float(np.log(1.5 * 1.25)), 8)
    (0.62860866, 0.62860866)
    """
    idx = np.arange(J.shape[-1])
    power, total = J, None  # type: tuple[nn.Tensor, nn.Tensor | None]
    for k in range(1, terms + 1):
        term = nn.getitem(power, (slice(None), idx, idx)).sum(axis=1) * ((-1) ** (k + 1) / k)
        total = term if total is None else total + term
        power = power @ J
    assert total is not None
    return total


class ResidualFlow(Flow):
    """An invertible residual block ``z = x + g(x)`` with ``g`` at most ``lipschitz``-Lipschitz.

    Parameters
    ----------
    dim : int
        Dimension.
    hidden : sequence of int
        Hidden widths of the tanh MLP ``g``.
    lipschitz : float
        The spectral-normalization bound ``c < 1`` on ``g``.
    terms : int
        Terms of the log-determinant power series.
    iterations : int
        Fixed-point iterations of the inverse.
    rng : Generator or int
        Initialization seed.

    Raises
    ------
    ValueError
        ``lipschitz`` not in ``(0, 1)``.

    Examples
    --------
    >>> f = ResidualFlow(2, hidden=[16], rng=0)
    >>> x = np.random.default_rng(1).normal(size=(3, 2))
    >>> bool(np.allclose(f.inverse(f.forward(x)).data, x))
    True
    """

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        lipschitz: float = 0.9,
        terms: int = 10,
        iterations: int = 100,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if not 0 < lipschitz < 1:
            raise ValueError(f"lipschitz must be in (0, 1), not {lipschitz}")
        self.dim, self.terms, self.iterations = dim, terms, iterations
        self.g = TanhMLP([dim, *hidden, dim], lipschitz=lipschitz, rng=rng)

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        return x + self.g(x), power_series_log_det(self.g.jacobian(x), self.terms)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        with nn.no_grad():
            x = z
            for _ in range(self.iterations):
                x = z - self.g(x)
        x = nn.Tensor(x.data)
        return x, power_series_log_det(self.g.jacobian(x), self.terms) * -1.0
