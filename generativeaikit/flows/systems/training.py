"""Training loops for flows: maximum likelihood on samples, reverse KL against an energy.

Maximum likelihood minimizes ``-E_data log p(x)``, which needs the cheap direction to
be :meth:`~generativeaikit.flows.Flow.forward`. Variational fitting (Rezende and Mohamed 2015)
minimizes ``KL(q || p) = E_q[log q(x) + u(x)] + log Z`` with ``x = f^{-1}(z)``, which
needs the cheap direction to be :meth:`~generativeaikit.flows.Flow.inverse`; ``log Z`` is a
constant, so the loss is an upper bound on ``-log Z``.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.flows.core.base import (
    FitResult,
    Flow,
    as_tensor,
    log_prob,
    standard_normal_log_prob,
)

__all__ = ["fit_flow", "fit_reverse_kl", "reverse_kl_loss"]

Energy = Callable[[nn.Tensor], nn.Tensor]


def fit_flow(
    flow: Flow,
    data: npt.ArrayLike,
    steps: int = 500,
    batch: int = 128,
    lr: float = 1e-2,
    seed: int = 0,
) -> FitResult:
    """Fit ``flow`` by maximum likelihood with Adam on random minibatches.

    Parameters
    ----------
    flow : Flow
        The model, trained in place.
    data : array_like
        ``(n, d)`` samples.
    steps, batch : int
        Adam steps and minibatch size.
    lr : float
        Learning rate.
    seed : int
        Minibatch seed.

    Returns
    -------
    FitResult
        The negative log-likelihood (nats per sample) at every step.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> x = np.random.default_rng(0).normal(size=(64, 2)) * 2.0
    >>> r = fit_flow(flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8])), x, steps=30)
    >>> bool(r.losses[-1] < r.losses[0])
    True
    """
    X = np.asarray(data, dtype=np.float64)
    gen = np.random.default_rng(seed)
    opt = nn.Adam(flow.parameters(), lr=lr)
    losses = np.empty(steps)
    start = time.perf_counter()
    for i in range(steps):
        xb = X[gen.integers(0, len(X), size=min(batch, len(X)))]
        loss = log_prob(flow, xb).mean() * -1.0
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[i] = loss.item()
    return FitResult(losses=losses, seconds=time.perf_counter() - start)


def reverse_kl_loss(flow: Flow, energy: Energy, z: npt.ArrayLike) -> nn.Tensor:
    """The Monte Carlo reverse-KL objective ``mean[log q(x) + u(x)]`` with ``x = f^{-1}(z)``.

    Parameters
    ----------
    flow : Flow
        The model ``q``; only its inverse direction is used.
    energy : callable
        ``u(x)`` on an ``(n, d)`` :class:`~generativeaikit.neural.Tensor`, returning ``(n,)``.
    z : array_like
        ``(n, d)`` standard normal draws.

    Returns
    -------
    Tensor
        Scalar loss in nats: an estimate of ``KL(q || p) - log Z``.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> f = flows.Scaling(2)
    >>> z = np.random.default_rng(0).normal(size=(4, 2))
    >>> loss = reverse_kl_loss(f, lambda x: (x * x).sum(axis=1) * 0.5, z)
    >>> round(loss.item(), 6)  # q equals the target: -log Z = -log(2 pi)
    -1.837877
    """
    zt = as_tensor(z)
    x, ld = flow.inverse_and_log_det(zt)
    log_q = standard_normal_log_prob(zt) - ld
    return (log_q + energy(x)).mean()


def fit_reverse_kl(
    flow: Flow,
    energy: Energy,
    steps: int = 500,
    batch: int = 128,
    lr: float = 1e-2,
    seed: int = 0,
) -> FitResult:
    """Fit ``q = flow`` to ``p = exp(-u) / Z`` by minimizing the reverse KL divergence.

    Parameters
    ----------
    flow : Flow
        The model; its :meth:`~generativeaikit.flows.Flow.inverse` is used, trained in place.
    energy : callable
        ``u(x)`` on an ``(n, d)`` :class:`~generativeaikit.neural.Tensor`, returning ``(n,)``.
    steps, batch : int
        Adam steps and Monte Carlo batch size.
    lr : float
        Learning rate.
    seed : int
        Noise seed.

    Returns
    -------
    FitResult
        :func:`reverse_kl_loss` at every step; it converges to ``-log Z`` from above.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> u = lambda x: ((x - 1.0) * (x - 1.0)).sum(axis=1) * 0.5
    >>> r = fit_reverse_kl(flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8])), u,
    ...                    steps=40, batch=32)
    >>> bool(r.losses[-5:].mean() < r.losses[:5].mean())
    True
    """
    gen = np.random.default_rng(seed)
    opt = nn.Adam(flow.parameters(), lr=lr)
    losses = np.empty(steps)
    start = time.perf_counter()
    for i in range(steps):
        loss = reverse_kl_loss(flow, energy, gen.normal(size=(batch, flow.dim)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[i] = loss.item()
    return FitResult(losses=losses, seconds=time.perf_counter() - start)
