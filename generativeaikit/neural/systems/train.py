"""The shared training loop."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.core.base import TrainResult
from generativeaikit.neural.core.tensor import Tensor
from generativeaikit.neural.systems.module import Module
from generativeaikit.neural.systems.optim import Optimizer, clip_grad_norm

__all__ = ["train"]


def train(
    model: Module,
    batches: Callable[[np.random.Generator], Any] | Iterable[Any],
    loss_fn: Callable[[Module, Any], Tensor],
    optimizer: Optimizer,
    steps: int,
    seed: int = DEFAULT_SEED,
    log_every: int = 100,
    schedule: Callable[[int], float] | None = None,
    clip: float | None = None,
) -> TrainResult:
    """Run ``steps`` optimizer steps of ``loss_fn(model, batch)`` and record the curve.

    Parameters
    ----------
    model : Module
        Put in training mode for the run; its previous mode is restored afterwards.
    batches : callable or iterable
        ``batches(rng)`` draws one batch from ``default_rng(seed)``, or an iterable
        yields them in order.
    loss_fn : callable
        ``loss_fn(model, batch)`` returns a scalar :class:`~generativeaikit.neural.Tensor`.
    optimizer : Optimizer
    steps : int
    seed : int
        Seed of the generator passed to ``batches``.
    log_every : int
        Width of the windows averaged into ``log_losses``.
    schedule : callable, optional
        ``schedule(step)`` sets ``optimizer.lr`` before each step.
    clip : float, optional
        Clip the global gradient norm to this value (:func:`clip_grad_norm`).

    Returns
    -------
    TrainResult

    Raises
    ------
    ValueError
        The iterable runs out before ``steps``.
    FloatingPointError
        The loss is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> layer = nn.Linear(1, 1, rng=0)
    >>> def loss(m, batch):
    ...     x, y = batch
    ...     return ((m(nn.Tensor(x)) - y) ** 2).mean()
    >>> def batch(rng):
    ...     x = rng.normal(size=(8, 1))
    ...     return x, 3 * x
    >>> out = nn.train(layer, batch, loss, nn.SGD(layer.parameters(), lr=0.1), steps=50)
    >>> bool(out.losses[-1] < 1e-3 < out.losses[0])
    True
    """
    if not isinstance(model, Module):
        raise TypeError("model must be a Module")
    if not isinstance(optimizer, Optimizer):
        raise TypeError("optimizer must be an Optimizer")
    _validation.integer(steps, "steps", minimum=1)
    _validation.seed(seed)
    _validation.integer(log_every, "log_every", minimum=1)
    if clip is not None:
        _validation.positive(clip, "clip")
    rng = np.random.default_rng(seed)
    iterator = None if callable(batches) else iter(batches)
    losses = np.empty(steps)
    lrs = np.empty(steps)
    norms = np.empty(steps)
    was_training = model.training
    model.train()
    start = time.perf_counter()
    try:
        for step in range(steps):
            if iterator is None:
                batch = batches(rng)  # type: ignore[operator]
            else:
                try:
                    batch = next(iterator)
                except StopIteration:
                    raise ValueError(f"batches ran out after {step} steps") from None
            if schedule is not None:
                optimizer.lr = float(schedule(step))
            optimizer.zero_grad()
            loss = loss_fn(model, batch)
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError(f"loss is {value} at step {step}")
            loss.backward()
            norms[step] = (
                _grad_norm(optimizer.params)
                if clip is None
                else clip_grad_norm(optimizer.params, clip)
            )
            optimizer.step()
            losses[step], lrs[step] = value, optimizer.lr
    finally:
        model.train(was_training)
    seconds = time.perf_counter() - start
    starts = np.arange(0, steps, log_every)
    ends = np.minimum(starts + log_every, steps)
    log_losses = np.array([losses[a:b].mean() for a, b in zip(starts, ends, strict=True)])
    return TrainResult(losses, lrs, norms, ends.astype(np.int64), log_losses, seconds)


def _grad_norm(params: list[Tensor]) -> float:
    return float(np.sqrt(sum(float(np.vdot(p.grad, p.grad)) for p in params if p.grad is not None)))
