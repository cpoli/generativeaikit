"""Frozen result dataclasses for :mod:`generativeaikit.neural.systems.history`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "ActivationScales",
    "CheckpointResult",
    "ForwardGradient",
    "LayerGradients",
    "LMSResult",
    "PerceptronResult",
    "Staircase",
]


@dataclass(frozen=True)
class PerceptronResult:
    """The outcome of :func:`~generativeaikit.neural.systems.history.perceptron`.

    Attributes
    ----------
    weights : numpy.ndarray
        The final weight vector, shape ``(d,)``.
    bias : float
        The final bias.
    mistakes : numpy.ndarray of int
        The number of updates (misclassified samples) in each epoch.
    converged : bool
        Whether the last epoch made no mistake, so the data were separated.
    """

    weights: npt.NDArray[np.float64]
    bias: float
    mistakes: npt.NDArray[np.int64]
    converged: bool

    @property
    def total_mistakes(self) -> int:
        """All updates over the run, the quantity Novikoff's theorem bounds."""
        return int(self.mistakes.sum())


@dataclass(frozen=True)
class LMSResult:
    """The outcome of :func:`~generativeaikit.neural.systems.history.lms`.

    Attributes
    ----------
    weights : numpy.ndarray
        The final weight vector, shape ``(d,)``.
    bias : float
        The final bias.
    mse : numpy.ndarray
        The mean squared error on the whole training set after each epoch.
    """

    weights: npt.NDArray[np.float64]
    bias: float
    mse: npt.NDArray[np.float64]


@dataclass(frozen=True)
class ForwardGradient:
    """A gradient computed by forward mode, one pass per input coordinate.

    Attributes
    ----------
    value : float
        ``f(x)``.
    grad : numpy.ndarray
        ``df/dx``, with the shape of ``x``.
    passes : int
        The number of forward evaluations needed: ``x.size``.
    """

    value: float
    grad: npt.NDArray[np.float64]
    passes: int


@dataclass(frozen=True)
class Staircase:
    """A one-hidden-layer sigmoid network built by hand: a smoothed staircase.

    ``g(x) = base + sum_i jumps[i] * sigmoid(steepness * (x - centers[i]))``, the
    construction behind Cybenko's (1989) universal approximation theorem.

    Attributes
    ----------
    centers : numpy.ndarray
        Where each hidden unit switches on, shape ``(n_units,)``.
    jumps : numpy.ndarray
        The output weight of each unit: the height of its step.
    base : float
        The output bias, ``f(a)``.
    steepness : float
        The common input weight of the hidden units.
    """

    centers: npt.NDArray[np.float64]
    jumps: npt.NDArray[np.float64]
    base: float
    steepness: float

    @property
    def n_units(self) -> int:
        """The number of hidden units."""
        return len(self.centers)

    def __call__(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Evaluate the network at ``x`` (any shape)."""
        z = self.steepness * (np.asarray(x, dtype=np.float64)[..., None] - self.centers)
        sig = 0.5 * (1.0 + np.tanh(0.5 * z))  # a sigmoid that never overflows
        return np.asarray(self.base + sig @ self.jumps, dtype=np.float64)


@dataclass(frozen=True)
class ActivationScales:
    """Signal sizes through a deep network at initialization.

    Attributes
    ----------
    forward_rms : numpy.ndarray
        Root mean square of each layer's output, shape ``(depth,)``, input side first.
    backward_rms : numpy.ndarray
        Root mean square of the gradient with respect to each layer's input.
    """

    forward_rms: npt.NDArray[np.float64]
    backward_rms: npt.NDArray[np.float64]


@dataclass(frozen=True)
class LayerGradients:
    """Per-layer gradient norms of a deep network, measured with reverse mode.

    Attributes
    ----------
    norms : numpy.ndarray
        Frobenius norm of the loss gradient with respect to each layer's input, the
        error signal that reaches the layer, shape ``(depth,)``, input side first.
    weight_norms : numpy.ndarray
        Frobenius norm of the loss gradient with respect to each weight matrix.
    activation : str
        The hidden activation.
    residual : bool
        Whether every layer had a skip connection.
    """

    norms: npt.NDArray[np.float64]
    weight_norms: npt.NDArray[np.float64]
    activation: str
    residual: bool

    @property
    def ratio(self) -> float:
        """``norms[0] / norms[-1]``: far below 1 when gradients vanish towards the input."""
        return float(self.norms[0] / self.norms[-1])


@dataclass(frozen=True)
class CheckpointResult:
    """The cost of one backward pass with gradient checkpointing.

    Attributes
    ----------
    loss : float
        The loss value.
    boundaries : tuple of int
        The layer index where each segment starts; the stored checkpoints.
    peak_activations : int
        The most layer outputs (including the input) held in memory at once.
    forward_calls : int
        Layer evaluations in total, recomputation included.
    """

    loss: float
    boundaries: tuple[int, ...]
    peak_activations: int
    forward_calls: int
