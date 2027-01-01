"""Invertible residual networks (Behrmann, Grathwohl, Chen, Duvenaud and Jacobsen 2019)
and Residual Flows (Chen, Behrmann, Duvenaud and Jacobsen 2019).

A residual block ``z = x + g(x)`` is invertible whenever ``g`` is a contraction
(Lipschitz constant ``c < 1``): the inverse is the Banach fixed point of
``x <- z - g(x)``, reached geometrically fast. Spectral normalization bounds ``c``.
The log-determinant is the power series
``log det(I + J) = sum_k (-1)^{k+1} tr(J^k) / k``, which converges because the
spectral radius of ``J`` is below one; it is truncated after ``terms`` terms.

Truncation biases the likelihood. Residual Flows stop the series at a random term instead
and divide each term by the probability of reaching it, a "Russian roulette" estimate whose
mean is the whole series.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow
from generativeaikit.flows.systems.networks import TanhMLP

__all__ = ["ResidualFlow", "power_series_log_det", "russian_roulette_log_det"]


def power_series_log_det(J: nn.Tensor, terms: int) -> nn.Tensor:
    """Approximate ``log det(I + J)`` by the first terms of its power series.

    The sum is ``sum_{k=1}^{terms} (-1)^{k+1} tr(J^k) / k``.

    Parameters
    ----------
    J : Tensor
        ``(n, d, d)`` matrices with spectral radius below 1.
    terms : int
        Number of terms kept, at least 1.

    Returns
    -------
    Tensor
        ``(n,)`` approximations of ``log det(I + J)``, in nats.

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


def russian_roulette_log_det(
    J: nn.Tensor, p: float = 0.25, kept: int = 1, seed: int | np.random.Generator = 0
) -> nn.Tensor:
    """Estimate ``log det(I + J)`` without bias from a random, finite number of terms.

    The first ``kept`` terms of the series are always computed. Each later one is reached
    with probability ``1 - p`` given the one before, independently for each row, and is
    divided by its probability ``P(N >= k) = (1 - p)^(k - kept)`` of being reached:

    ``sum_{k=1}^{N} (-1)^{k+1} tr(J^k) / (k P(N >= k))``.

    Parameters
    ----------
    J : Tensor
        ``(n, d, d)`` matrices with spectral radius below 1.
    p : float
        Probability of stopping after each term beyond the first ``kept``, in ``(0, 1)``. The
        variance is finite when the spectral radius is below ``sqrt(1 - p)``.
    kept : int
        Number of terms that are always computed, at least 1.
    seed : int or Generator
        Seed or generator of the stopping times.

    Returns
    -------
    Tensor
        ``(n,)`` unbiased estimates of ``log det(I + J)``, in nats, differentiable in ``J``.

    Raises
    ------
    ValueError
        ``p`` outside ``(0, 1)`` or ``kept`` below 1.

    References
    ----------
    Chen, R. T. Q., Behrmann, J., Duvenaud, D. and Jacobsen, J.-H. (2019). Residual flows
    for invertible generative modeling. NeurIPS.

    Examples
    --------
    >>> J = nn.Tensor(np.tile([[0.5, 0.0], [0.0, 0.25]], (20000, 1, 1)))
    >>> estimates = russian_roulette_log_det(J, p=0.5, seed=0).data
    >>> bool(np.isclose(estimates.mean(), np.log(1.5 * 1.25), atol=0.005))
    True
    >>> bool(np.isclose(power_series_log_det(J, 2).data[0], np.log(1.5 * 1.25), atol=0.03))
    False
    """
    if not 0 < p < 1:
        raise ValueError(f"p must be in (0, 1), not {p}")
    if kept < 1:
        raise ValueError(f"kept must be at least 1, not {kept}")
    gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    last = kept - 1 + gen.geometric(p, size=J.shape[0])
    idx = np.arange(J.shape[-1])
    power, total = J, nn.Tensor(np.zeros(J.shape[0]))
    for k in range(1, int(np.max(last)) + 1):
        reached = (last >= k) / (1 - p) ** max(k - kept, 0)
        trace = nn.getitem(power, (slice(None), idx, idx)).sum(axis=1)
        total = total + trace * (reached * ((-1) ** (k + 1) / k))
        power = power @ J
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
        Terms of the log-determinant power series; with ``roulette``, the terms that are
        always computed.
    iterations : int
        Fixed-point iterations of the inverse.
    rng : Generator or int
        Initialization seed, also used for the roulette's stopping times.
    roulette : float or None
        If set, replace the truncated series by :func:`russian_roulette_log_det` with this
        stopping probability: every evaluation of the log-determinant is then random and
        unbiased.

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
        roulette: float | None = None,
    ) -> None:
        super().__init__()
        if not 0 < lipschitz < 1:
            raise ValueError(f"lipschitz must be in (0, 1), not {lipschitz}")
        self.dim, self.terms, self.iterations = dim, terms, iterations
        self.g = TanhMLP([dim, *hidden, dim], lipschitz=lipschitz, rng=rng)
        self.roulette = roulette
        self.gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    def _log_det(self, x: nn.Tensor) -> nn.Tensor:
        J = self.g.jacobian(x)
        if self.roulette is None:
            return power_series_log_det(J, self.terms)
        return russian_roulette_log_det(J, self.roulette, self.terms, self.gen)

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Add the residual ``g(x)`` to each row.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` values of the truncated power series of ``log det(I + dg/dx)``, in nats,
            or unbiased random estimates of the whole series with ``roulette``.
        """
        return x + self.g(x), self._log_det(x)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Solve ``x = z - g(x)`` by fixed-point iteration.

        The solution is a constant in the backward pass; the log-determinant stays
        differentiable in the weights of ``g``.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` values of minus the same series at ``x``, in nats.
        """
        with nn.no_grad():
            x = z
            for _ in range(self.iterations):
                x = z - self.g(x)
        x = nn.Tensor(x.data)
        return x, self._log_det(x) * -1.0
