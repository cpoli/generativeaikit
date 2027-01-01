"""Frozen result dataclasses shared by :mod:`generativeaikit.recurrent`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = [
    "BPTTResult",
    "CapacityCurve",
    "GradientFlow",
    "HopfieldNetwork",
    "HopfieldRecall",
    "RNNParams",
    "RecallCurve",
    "Reservoir",
    "ScanResult",
    "TitansResult",
]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = FloatArray = np.ndarray


@dataclass(frozen=True)
class ScanResult:
    """Outputs of a sequence layer and the state it ends in.

    Attributes
    ----------
    outputs : numpy.ndarray
        ``(T, d_v)`` output at every step.
    state : numpy.ndarray
        The final recurrent state, for example ``(d_k, d_v)`` for a linear-attention
        memory or ``(D, N)`` for a selective state space; its shape depends on the model.
    """

    outputs: FloatArray
    state: FloatArray


@dataclass(frozen=True)
class HopfieldNetwork:
    """A classical Hopfield network built by the Hebb rule.

    Attributes
    ----------
    weights : numpy.ndarray
        ``(N, N)`` symmetric weights with a zero diagonal.
    patterns : numpy.ndarray
        ``(P, N)`` stored patterns of ``±1``.
    """

    weights: FloatArray
    patterns: FloatArray


@dataclass(frozen=True)
class HopfieldRecall:
    """The trajectory of an asynchronous Hopfield recall.

    Attributes
    ----------
    states : numpy.ndarray
        ``(sweeps + 1, N)`` state after each full sweep, starting with the cue.
    energies : numpy.ndarray
        ``(sweeps + 1,)`` energy :math:`-\\tfrac12 s^\\top W s` of each state.
    """

    states: FloatArray
    energies: FloatArray

    @property
    def final(self) -> FloatArray:
        """The ``(N,)`` state after the last sweep or step, the retrieved pattern."""
        return np.asarray(self.states[-1], dtype=np.float64)


@dataclass(frozen=True)
class CapacityCurve:
    """Recall success against memory load.

    Attributes
    ----------
    loads : numpy.ndarray
        ``(L,)`` number of stored patterns divided by the dimension.
    success : numpy.ndarray
        ``(L,)`` recall quality at each load; :func:`~generativeaikit.recurrent.capacity_curve`
        reports the mean overlap with the stored pattern, 1 for perfect recall.
    """

    loads: FloatArray
    success: FloatArray


@dataclass(frozen=True)
class RNNParams:
    """Weights of a one-layer tanh RNN with a softmax readout.

    ``h_t = tanh(W_x[x_t] + h_{t-1} W_h + b)`` and ``logits_t = h_t W_y + c``.

    Attributes
    ----------
    W_x : numpy.ndarray
        ``(V, H)`` input weights; row ``x_t`` is the input of a one-hot token.
    W_h : numpy.ndarray
        ``(H, H)`` recurrent weights.
    b : numpy.ndarray
        ``(H,)`` hidden bias.
    W_y : numpy.ndarray
        ``(H, V)`` output weights.
    c : numpy.ndarray
        ``(V,)`` output bias.
    """

    W_x: FloatArray
    W_h: FloatArray
    b: FloatArray
    W_y: FloatArray
    c: FloatArray


@dataclass(frozen=True)
class BPTTResult:
    """Loss and gradients from backpropagation through time.

    Attributes
    ----------
    loss : float
        Mean cross-entropy over the sequence.
    grads : RNNParams
        Gradients of ``loss`` with the same fields as the parameters.
    hidden : numpy.ndarray
        ``(T, H)`` hidden states of the forward pass.
    """

    loss: float
    grads: RNNParams
    hidden: FloatArray


@dataclass(frozen=True)
class GradientFlow:
    """How the gradient of a late quantity depends on earlier states.

    Attributes
    ----------
    lags : numpy.ndarray
        ``(L,)`` distance ``T - t`` in steps.
    norms : numpy.ndarray
        ``(L,)`` gradient norm at each lag, for example
        :math:`\\lVert \\partial h_T / \\partial h_t \\rVert_2`.
    """

    lags: IntArray
    norms: FloatArray


@dataclass(frozen=True)
class RecallCurve:
    """Associative-recall accuracy of several memories.

    Attributes
    ----------
    methods : tuple of str
        Name of each memory, one per row of ``accuracy``.
    x : numpy.ndarray
        ``(L,)`` the swept quantity: number of stored pairs, or distance to the
        queried pair.
    accuracy : numpy.ndarray
        ``(len(methods), L)`` fraction of queries answered correctly.
    """

    methods: tuple[str, ...]
    x: IntArray
    accuracy: FloatArray

    def of(self, method: str) -> FloatArray:
        """The accuracy of one memory along the sweep.

        Parameters
        ----------
        method
            Name of the memory, one of :attr:`methods`.

        Returns
        -------
        numpy.ndarray
            ``(L,)`` accuracy at each entry of :attr:`x`.

        Raises
        ------
        KeyError
            ``method`` is not in :attr:`methods`.
        """
        if method not in self.methods:
            raise KeyError(method)
        return np.asarray(self.accuracy[self.methods.index(method)], dtype=np.float64)


@dataclass(frozen=True)
class TitansResult:
    """A pass of a test-time-trained memory over a sequence.

    Attributes
    ----------
    outputs : numpy.ndarray
        ``(T, d_v)`` retrieval for each query after that step's write.
    surprise : numpy.ndarray
        ``(T,)`` gradient norm of the associative loss at each step, before the write.
    losses : numpy.ndarray
        ``(T,)`` associative loss :math:`\\tfrac12\\lVert M(k_t) - v_t\\rVert^2` before the write.
    """

    outputs: FloatArray
    surprise: FloatArray
    losses: FloatArray


@dataclass(frozen=True)
class Reservoir:
    """The fixed random weights of an echo state network.

    Attributes
    ----------
    input_weights : numpy.ndarray
        ``(input_size, H)`` weights from the input to the units.
    weights : numpy.ndarray
        ``(H, H)`` recurrent weights.
    """

    input_weights: FloatArray
    weights: FloatArray
