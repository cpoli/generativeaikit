"""Gradient checkpointing (Chen et al. 2016): trade recomputation for memory."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.neural.core.tensor import Tensor, no_grad
from generativeaikit.neural.systems.history.base import CheckpointResult

__all__ = ["checkpointed_backward", "segment_boundaries"]

Layer = Callable[[Tensor], Tensor]


def segment_boundaries(n_layers: int, segments: int) -> tuple[int, ...]:
    """Start indices of ``segments`` near-equal runs of ``n_layers`` layers.

    Parameters
    ----------
    n_layers : int
        Number of layers.
    segments : int
        Number of segments, at most `n_layers`.

    Returns
    -------
    tuple of int
        Index of the first layer of each segment.

    Examples
    --------
    >>> from generativeaikit.neural.systems.history import segment_boundaries
    >>> segment_boundaries(10, 3)
    (0, 3, 6)
    """
    _validation.integer(n_layers, "n_layers", minimum=1)
    _validation.integer(segments, "segments", minimum=1)
    if segments > n_layers:
        raise ValueError("segments must not exceed n_layers")
    return tuple(int(b) for b in np.linspace(0, n_layers, segments, endpoint=False))


def checkpointed_backward(
    layers: Sequence[Layer],
    x: np.ndarray,
    loss_fn: Callable[[Tensor], Tensor],
    segments: int | None = None,
) -> CheckpointResult:
    """Backpropagate through ``layers`` storing only the input of each segment.

    A first pass under :class:`~generativeaikit.neural.no_grad` keeps the segment inputs (the
    checkpoints) and drops everything else. The backward pass then goes segment by
    segment from the end: it recomputes the segment with the tape on, seeds its output
    with the adjoint coming from the segment above, and reads the adjoint of the
    segment input for the one below. Parameter gradients accumulate exactly as in
    ordinary backpropagation.

    With ``k`` segments of ``n / k`` layers the peak is about ``k + n / k`` stored
    activations, ``2 sqrt(n)`` at ``k = sqrt(n)``, for one extra forward pass.

    Parameters
    ----------
    layers : sequence of callable
        Each maps a :class:`~generativeaikit.neural.Tensor` to a Tensor (modules work).
    x : numpy.ndarray
        The network input.
    loss_fn : callable
        Maps the last output to a scalar Tensor.
    segments : int, optional
        ``round(sqrt(len(layers)))`` by default; ``1`` is ordinary backpropagation.

    Returns
    -------
    CheckpointResult

    References
    ----------
    T. Chen, B. Xu, C. Zhang and C. Guestrin, "Training deep nets with sublinear memory
    cost", arXiv:1604.06174, 2016.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.neural.systems.history import checkpointed_backward
    >>> layers = [nn.Linear(4, 4, rng=i) for i in range(9)]
    >>> r = checkpointed_backward(layers, np.ones((2, 4)), lambda h: h.sum())
    >>> r.boundaries, r.peak_activations, r.forward_calls
    ((0, 3, 6), 6, 15)
    """
    n = len(layers)
    if n == 0:
        raise ValueError("need at least one layer")
    if segments is None:
        segments = max(1, round(np.sqrt(n)))
    bounds = segment_boundaries(n, segments)
    ends = (*bounds[1:], n)
    calls = 0
    checkpoints = [np.asarray(x, dtype=np.float64)]
    with no_grad():
        h = Tensor(checkpoints[0])
        for i in range(bounds[-1]):
            h = layers[i](h)
            calls += 1
            if i + 1 in bounds:
                checkpoints.append(h.data)
    peak = len(checkpoints) + 1
    upstream: np.ndarray | None = None
    loss_value = 0.0
    for j in reversed(range(len(bounds))):
        inp = Tensor(checkpoints[j], requires_grad=True)
        h = inp
        for i in range(bounds[j], ends[j]):
            h = layers[i](h)
            calls += 1
        peak = max(peak, j + 1 + ends[j] - bounds[j])  # checkpoints 0..j and this segment
        if upstream is None:
            loss = loss_fn(h)
            loss_value = loss.item()
            loss.backward()
        else:
            h.backward(grad=upstream)
        upstream = inp.grad
        checkpoints.pop()
    return CheckpointResult(loss_value, bounds, peak, calls)
