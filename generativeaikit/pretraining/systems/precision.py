"""Mixed-precision training with float16 and loss scaling, simulated in NumPy.

The model keeps float64 *master* weights. Each step rounds a copy of the weights to
float16 for the forward and backward pass, casts the (scaled) gradients to float16, where
small entries flush to zero and large ones overflow to ``inf``, then unscales them in
float64 and updates the master weights.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import FloatArray, MixedPrecisionResult

__all__ = ["FLOAT16_MAX", "FLOAT16_TINY", "LossScaler", "mixed_precision_train", "to_float16"]

FLOAT16_MAX = float(np.finfo(np.float16).max)
"""The largest finite float16, 65504."""
FLOAT16_TINY = float(np.finfo(np.float16).smallest_subnormal)
"""The smallest positive float16, :math:`2^{-24} \\approx 6 \\times 10^{-8}`."""


def to_float16(x: np.ndarray[Any, Any]) -> FloatArray:
    """Round ``x`` to the nearest float16 and return it as float64.

    Parameters
    ----------
    x
        Array of any shape.

    Returns
    -------
    numpy.ndarray
        The rounded values, in float64 and the shape of ``x``. Values beyond the float16
        range (about 65504) become infinite.

    Examples
    --------
    >>> generativeaikit.pretraining.to_float16(np.array([1e-9, 1.0001, 1e5])).tolist()
    [0.0, 1.0, inf]
    """
    with np.errstate(over="ignore"):
        return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)


class LossScaler:
    """Multiply the loss by ``scale`` so small gradients survive float16.

    With ``dynamic=True`` (Micikevicius et al. 2018, sec. 3.2), an overflow skips the
    step and multiplies the scale by ``backoff``; after ``growth_interval`` clean steps
    in a row it is multiplied by ``growth``. With ``dynamic=False`` the scale is fixed
    and overflowing gradients are applied, which turns the weights into ``inf``/``nan``.

    Parameters
    ----------
    scale
        Initial loss scale.
    dynamic
        Adapt the scale to overflows; ``False`` keeps it fixed.
    growth
        Factor applied after ``growth_interval`` clean steps in a row.
    backoff
        Factor applied after an overflow.
    growth_interval
        Number of clean steps before the scale grows.

    Examples
    --------
    >>> s = generativeaikit.pretraining.LossScaler(8.0, growth_interval=2)
    >>> [s.update(ok) for ok in (False, True, True)], s.scale
    ([False, True, True], 8.0)
    """

    def __init__(
        self,
        scale: float = 2.0**15,
        dynamic: bool = True,
        growth: float = 2.0,
        backoff: float = 0.5,
        growth_interval: int = 200,
    ) -> None:
        _validation.positive(scale, "scale")
        _validation.positive(growth, "growth")
        _validation.probability(backoff, "backoff")
        _validation.integer(growth_interval, "growth_interval", minimum=1)
        self.scale, self.dynamic = float(scale), dynamic
        self.growth, self.backoff, self.growth_interval = growth, backoff, growth_interval
        self._clean = 0

    def update(self, finite: bool) -> bool:
        """Record whether the gradients were finite; return whether to take the step.

        Parameters
        ----------
        finite
            Whether every gradient of this step was finite.

        Returns
        -------
        bool
            ``False`` after an overflow under dynamic scaling, otherwise ``True``.
        """
        if not self.dynamic:
            return True
        if not finite:
            self.scale *= self.backoff
            self._clean = 0
            return False
        self._clean += 1
        if self._clean == self.growth_interval:
            self.scale *= self.growth
            self._clean = 0
        return True


def mixed_precision_train(
    model: nn.Module,
    batches: Callable[[np.random.Generator], Any] | Iterable[Any],
    loss_fn: Callable[[nn.Module, Any], nn.Tensor],
    optimizer: nn.Optimizer,
    steps: int,
    scaler: LossScaler | None = None,
    seed: int = DEFAULT_SEED,
) -> MixedPrecisionResult:
    """Train with float16 weights and gradients over float64 master weights.

    ``scaler=None`` means no loss scaling (a scale of 1). The run stops early, filling
    the remaining ``losses`` with ``nan``, once the weights stop being finite.

    Parameters
    ----------
    model
        The model to train, in place.
    batches
        A function ``rng -> batch``, or an iterable of at least ``steps`` batches.
    loss_fn
        Maps ``(model, batch)`` to a scalar loss tensor.
    optimizer
        Optimizer over the model's parameters.
    steps
        Number of training steps.
    scaler
        Loss scaler; its scale is updated in place.
    seed
        Seed of the generator passed to ``batches``.

    Returns
    -------
    generativeaikit.pretraining.core.base.MixedPrecisionResult
        The unscaled losses, and the scale, skips and underflow of every step.

    References
    ----------
    P. Micikevicius et al., "Mixed precision training", *ICLR*, 2018, sec. 3.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> layer = nn.Linear(1, 1, rng=0)
    >>> def batch(rng):
    ...     x = rng.normal(size=(8, 1))
    ...     return x, 3 * x
    >>> def loss(m, b):
    ...     return ((m(nn.Tensor(b[0])) - b[1]) ** 2).mean()
    >>> out = generativeaikit.pretraining.mixed_precision_train(
    ...     layer, batch, loss, nn.SGD(layer.parameters(), lr=0.1), 50)
    >>> bool(out.losses[-1] < 1e-3)
    True
    """
    _validation.integer(steps, "steps", minimum=1)
    _validation.seed(seed)
    scaler = LossScaler(1.0, dynamic=False) if scaler is None else scaler
    rng = np.random.default_rng(seed)
    iterator = None if callable(batches) else iter(batches)
    params = optimizer.params
    losses = np.full(steps, np.nan)
    scales, skipped, underflow = np.ones(steps), np.zeros(steps, bool), np.zeros(steps)
    for step in range(steps):
        batch = batches(rng) if iterator is None else next(iterator)  # type: ignore[operator]
        master = [p.data.copy() for p in params]
        for p in params:
            p.data[...] = to_float16(p.data)
        optimizer.zero_grad()
        with np.errstate(all="ignore"):
            loss = loss_fn(model, batch)
            (loss * scaler.scale).backward()
        for p, m in zip(params, master, strict=True):
            p.data[...] = m
        scales[step] = scaler.scale
        losses[step] = loss.item()
        if not np.isfinite(losses[step]):
            break
        nonzero = zero = 0
        finite = True
        for p in params:
            if p.grad is None:
                continue
            g16 = to_float16(p.grad)
            zero += int(np.sum((g16 == 0) & (p.grad != 0)))
            nonzero += int(np.sum(p.grad != 0))
            finite &= bool(np.isfinite(g16).all())
            p.grad = g16 / scaler.scale
        underflow[step] = zero / max(nonzero, 1)
        if scaler.update(finite):
            with np.errstate(all="ignore"):
                optimizer.step()
        else:
            skipped[step] = True
    return MixedPrecisionResult(losses, scales, skipped, underflow)
