"""Frozen result dataclasses shared by :mod:`generativeaikit.attention`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = ["PositionLoss", "SaturationResult", "SinkProfile"]

if TYPE_CHECKING:
    Array = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = Array = np.ndarray


@dataclass(frozen=True)
class SaturationResult:
    """How dot-product logits and the softmax behave as the key width grows.

    Attributes
    ----------
    dims
        ``(m,)`` key widths ``d``.
    logit_std
        ``(m,)`` standard deviation of the logits; ``sqrt(d)`` unscaled, ``1`` scaled.
    entropy
        ``(m,)`` mean softmax entropy in nats; ``log(n_keys)`` is uniform attention.
    jacobian_norm
        ``(m,)`` mean Frobenius norm of the softmax Jacobian ``diag(p) - p p^T``, which
        goes to zero as the softmax saturates and its gradient vanishes.
    scaled
        Whether the logits were divided by ``sqrt(d)``.
    """

    dims: IntArray
    logit_std: Array
    entropy: Array
    jacobian_norm: Array
    scaled: bool


@dataclass(frozen=True)
class PositionLoss:
    """Next-token loss at each position, for train-short, test-long curves.

    Attributes
    ----------
    positions
        ``(n,)`` index of the predicted token in the sequence.
    loss
        ``(n,)`` mean cross-entropy in nats at that position, ``nan`` where no target
        is scored.
    accuracy
        ``(n,)`` mean greedy accuracy at that position, ``nan`` where none is scored.
    """

    positions: IntArray
    loss: Array
    accuracy: Array

    def mean(self, start: int = 0, stop: int | None = None) -> float:
        """The mean loss over scored positions in ``[start, stop)``.

        Parameters
        ----------
        start : int
            The first position included (default 0).
        stop : int, optional
            The first position excluded; by default every position from ``start`` is included.

        Returns
        -------
        float
            The mean loss in nats, ignoring positions that are not scored.
        """
        sel = (self.positions >= start) & (self.positions < (stop or self.positions[-1] + 1))
        return float(np.nanmean(self.loss[sel]))


@dataclass(frozen=True)
class SinkProfile:
    """The attention mass every head puts on the first token (Xiao et al. 2023).

    Attributes
    ----------
    mass
        ``(layers, heads)`` mean weight on key 0 over queries ``t >= start``.
    uniform
        The same mean if every query attended uniformly to its ``t + 1`` keys.
    """

    mass: Array
    uniform: float
