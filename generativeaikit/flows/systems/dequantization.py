"""Dequantization: fitting a continuous flow to discrete data.

A density fitted to integers can put unbounded mass density on them, so its likelihood
means nothing. Adding noise ``u`` in ``[0, 1)^d`` repairs this: the discrete model
``P(x) = int_[0,1)^d p(x + u) du`` is a proper distribution, and by Jensen's inequality

``log P(x) >= E_{u ~ q(u | x)} [log p(x + u) - log q(u | x)]``.

Uniform noise, ``q = 1``, is the classical choice (Uria, Murray and Larochelle 2013; Theis,
van den Oord and Bethge 2015). It asks the flow to fill every unit cell evenly, which a
smooth map cannot do. Flow++ (Ho, Chen, Srinivas, Duan and Abbeel 2019) learns ``q``
instead, a second flow conditioned on ``x``, and the bound tightens.

Levels ``0..K-1`` are rescaled to ``y = 4 (x + u) / K - 2`` before they enter the flow, so
the data cover ``[-2, 2)``; the constant ``d log(4 / K)`` is included in every likelihood.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import FitResult, Flow, log_prob
from generativeaikit.flows.systems.networks import TanhMLP

__all__ = ["VariationalDequantizer", "dequantized_log_prob", "discrete_log_prob", "fit_dequantized"]

Array = npt.NDArray[np.float64]

SPAN = 4.0
"""Width of the interval that the ``K`` levels are rescaled to."""


class VariationalDequantizer(nn.Module):
    """Learned dequantization noise ``u = sigmoid(mu(x) + exp(s(x)) eps)`` in ``(0, 1)^d``.

    A one-layer conditional flow with diagonal scale, where Flow++ stacks several coupling
    layers.

    Parameters
    ----------
    dim : int
        Number of discrete variables.
    levels : int
        Number of values ``K`` of each variable.
    hidden : sequence of int
        Hidden widths of the network computing ``mu`` and ``s``.
    rng : Generator or int
        Initialization seed or generator.

    Examples
    --------
    >>> q = VariationalDequantizer(2, levels=8, rng=0)
    >>> u, log_q = q(np.array([[0, 7]]), np.zeros((1, 2)))
    >>> bool(np.all((u.data > 0) & (u.data < 1))), log_q.shape
    (True, (1,))
    """

    def __init__(
        self,
        dim: int,
        levels: int,
        hidden: Sequence[int] = (32, 32),
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        self.dim, self.levels = dim, levels
        self.net = TanhMLP([dim, *hidden, 2 * dim], scale=0.1, rng=rng)
        # a logistic-normal of scale 1.6 is close to uniform: start there
        bias = self.net.layers[-1].bias
        assert bias is not None
        bias.data[dim:] = np.log(1.6)

    def forward(self, x: npt.ArrayLike, eps: npt.ArrayLike) -> tuple[nn.Tensor, nn.Tensor]:
        """Turn standard normal noise into dequantization noise for each row.

        Parameters
        ----------
        x : array_like
            ``(n, d)`` integers in ``0..K-1``.
        eps : array_like
            ``(n, d)`` standard normal draws.

        Returns
        -------
        u : Tensor
            ``(n, d)`` noise in ``(0, 1)``, differentiable in the parameters.
        log_q : Tensor
            ``(n,)`` log-densities ``log q(u | x)``, in nats.
        """
        e = np.asarray(eps, dtype=np.float64)
        centred = SPAN * (np.asarray(x, dtype=np.float64) + 0.5) / self.levels - SPAN / 2
        out = self.net(nn.Tensor(centred))
        mu = nn.getitem(out, (slice(None), slice(0, self.dim)))
        s = nn.getitem(out, (slice(None), slice(self.dim, None)))
        v = mu + nn.exp(s) * e
        # log sigmoid'(v) = -softplus(v) - softplus(-v)
        log_slope = (nn.softplus(v) + nn.softplus(v * -1.0)) * -1.0
        log_normal = -0.5 * (e**2).sum(axis=1) - 0.5 * self.dim * np.log(2 * np.pi)
        return nn.sigmoid(v), (s + log_slope).sum(axis=1) * -1.0 + log_normal


def _rescaled_log_prob(flow: Flow, y: nn.Tensor, levels: int) -> nn.Tensor:
    constant = float(y.shape[1] * np.log(SPAN / levels))
    return log_prob(flow, y * (SPAN / levels) - SPAN / 2) + constant


def dequantized_log_prob(
    flow: Flow,
    x: npt.ArrayLike,
    levels: int,
    dequantizer: VariationalDequantizer | None = None,
    samples: int = 1,
    seed: int | np.random.Generator = 0,
) -> nn.Tensor:
    """A lower bound, in expectation, on the discrete log-likelihood ``log P(x)``.

    With weights ``w_k = p(x + u_k) / q(u_k | x)``, returns ``log mean_k w_k``. One sample
    gives the dequantization bound; more samples give the tighter importance-weighted bound
    that Flow++ reports at test time.

    Parameters
    ----------
    flow : Flow
        A density model of the rescaled data.
    x : array_like
        ``(n, d)`` integers in ``0..levels-1``.
    levels : int
        Number of values of each variable.
    dequantizer : VariationalDequantizer or None
        The noise distribution ``q``; ``None`` is uniform noise.
    samples : int
        Noise draws per row.
    seed : int or Generator
        Noise seed or generator.

    Returns
    -------
    Tensor
        ``(n,)`` values in nats, differentiable in the flow and the dequantizer.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> f = flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8], seed=0))
    >>> x = np.array([[0, 3], [2, 2]])
    >>> bound = dequantized_log_prob(f, np.repeat(x, 4000, axis=0), levels=4).data
    >>> exact = discrete_log_prob(f, x, levels=4)
    >>> bool(np.all(bound.reshape(2, -1).mean(axis=1) < exact))
    True
    """
    gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    X = np.repeat(np.asarray(x, dtype=np.float64), samples, axis=0)
    if dequantizer is None:
        log_w = _rescaled_log_prob(flow, nn.Tensor(X + gen.uniform(size=X.shape)), levels)
    else:
        u, log_q = dequantizer(X, gen.normal(size=X.shape))
        log_w = _rescaled_log_prob(flow, u + X, levels) - log_q
    return nn.logsumexp(nn.reshape(log_w, (-1, samples)), axis=1) - float(np.log(samples))


def discrete_log_prob(flow: Flow, x: npt.ArrayLike, levels: int, n: int = 20) -> Array:
    """The discrete log-likelihood ``log int_[0,1)^d p(x + u) du`` by a midpoint rule.

    Needs ``n**d`` evaluations of the flow per row, so it is meant for ``d <= 3``.

    Parameters
    ----------
    flow : Flow
        A density model of the rescaled data.
    x : array_like
        ``(m, d)`` integers in ``0..levels-1``.
    levels : int
        Number of values of each variable.
    n : int
        Midpoints per axis of the unit cell.

    Returns
    -------
    numpy.ndarray
        ``(m,)`` log-probabilities, in nats.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> f = flows.FlowSequence(flows.coupling_stack(1 + 1, 2, hidden=[8], seed=0))
    >>> cells = np.stack(np.meshgrid(np.arange(4), np.arange(4)), axis=-1).reshape(-1, 2)
    >>> total = np.exp(discrete_log_prob(f, cells, levels=4)).sum()
    >>> bool(0.85 < total < 1)  # the rest of the mass lies outside the 16 cells
    True
    """
    X = np.asarray(x, dtype=np.float64)
    d = X.shape[1]
    mid = (np.arange(n) + 0.5) / n
    u = np.stack(np.meshgrid(*[mid] * d, indexing="ij"), axis=-1).reshape(-1, d)
    with nn.no_grad():
        y = nn.Tensor((X[:, None, :] + u[None]).reshape(-1, d))
        lp = nn.reshape(_rescaled_log_prob(flow, y, levels), (len(X), len(u)))
        return np.asarray((nn.logsumexp(lp, axis=1) - np.log(len(u))).data)


def fit_dequantized(
    flow: Flow,
    data: npt.ArrayLike,
    levels: int,
    dequantizer: VariationalDequantizer | None = None,
    steps: int = 500,
    batch: int = 128,
    lr: float = 5e-3,
    seed: int = 0,
    train_flow: bool = True,
) -> FitResult:
    """Maximize the dequantization bound over the flow and, if given, the noise.

    Parameters
    ----------
    flow : Flow
        The model, trained in place.
    data : array_like
        ``(n, d)`` integers in ``0..levels-1``.
    levels : int
        Number of values of each variable.
    dequantizer : VariationalDequantizer or None
        Learned noise, trained in place together with the flow; ``None`` is uniform noise.
    steps, batch : int
        Adam steps and minibatch size.
    lr : float
        Learning rate.
    seed : int
        Seed of the minibatches and the noise.
    train_flow : bool
        If false, only the dequantizer is trained, which tightens the bound of a fixed flow.

    Returns
    -------
    FitResult
        Minus the bound (nats per sample) at every step.

    Raises
    ------
    ValueError
        Nothing to train: ``train_flow`` is false and there is no dequantizer.

    Examples
    --------
    >>> from generativeaikit import flows
    >>> x = np.random.default_rng(0).integers(0, 2, size=(64, 2))
    >>> f = flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8], seed=0))
    >>> r = fit_dequantized(f, x, levels=8, steps=30)
    >>> bool(r.losses[-1] < r.losses[0])
    True
    """
    X = np.asarray(data, dtype=np.float64)
    gen = np.random.default_rng(seed)
    if not train_flow and dequantizer is None:
        raise ValueError("nothing to train: pass a dequantizer or set train_flow=True")
    params = list(flow.parameters()) if train_flow else []
    if dequantizer is not None:
        params += list(dequantizer.parameters())
    opt = nn.Adam(params, lr=lr)
    losses = np.empty(steps)
    start = time.perf_counter()
    for i in range(steps):
        xb = X[gen.integers(0, len(X), size=min(batch, len(X)))]
        loss = dequantized_log_prob(flow, xb, levels, dequantizer, seed=gen).mean() * -1.0
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[i] = loss.item()
    return FitResult(losses=losses, seconds=time.perf_counter() - start)
