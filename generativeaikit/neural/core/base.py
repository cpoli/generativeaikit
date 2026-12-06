"""Frozen result dataclasses shared by :mod:`generativeaikit.neural`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = ["GPTConfig", "GradcheckResult", "TrainResult"]


@dataclass(frozen=True)
class GradcheckResult:
    """The outcome of :func:`generativeaikit.neural.gradcheck`.

    Attributes
    ----------
    passed : bool
        Every analytic gradient is ``numpy.allclose`` to its finite-difference estimate.
    max_abs_error : float
        The largest ``|analytic - numeric|`` over all checked entries.
    max_rel_error : float
        The largest ``|analytic - numeric| / |numeric|`` over all checked entries.
    analytic : tuple of numpy.ndarray
        The reverse-mode gradient of each input that requires one, in float64.
    numeric : tuple of numpy.ndarray
        The central-difference gradient of the same inputs.
    """

    passed: bool
    max_abs_error: float
    max_rel_error: float
    analytic: tuple[npt.NDArray[np.float64], ...]
    numeric: tuple[npt.NDArray[np.float64], ...]


@dataclass(frozen=True)
class TrainResult:
    """The record of one :func:`generativeaikit.neural.train` run.

    Attributes
    ----------
    losses : numpy.ndarray
        The training loss at every step, shape ``(steps,)``.
    lrs : numpy.ndarray
        The learning rate used at every step.
    grad_norms : numpy.ndarray
        The global gradient norm at every step, before any clipping.
    log_steps : numpy.ndarray of int
        The (0-based) steps that close each logging window of ``log_every`` steps.
    log_losses : numpy.ndarray
        The mean loss over each logging window: a smoothed loss curve.
    seconds : float
        Wall-clock time of the whole run.
    """

    losses: npt.NDArray[np.float64]
    lrs: npt.NDArray[np.float64]
    grad_norms: npt.NDArray[np.float64]
    log_steps: npt.NDArray[np.int64]
    log_losses: npt.NDArray[np.float64]
    seconds: float

    @property
    def seconds_per_step(self) -> float:
        """Mean wall-clock seconds per step."""
        return self.seconds / len(self.losses)


@dataclass(frozen=True)
class GPTConfig:
    """The shape of a :class:`generativeaikit.neural.TinyGPT`.

    Attributes
    ----------
    vocab : int
        Vocabulary size (65 for Shakespeare characters).
    d_model : int
        Model width.
    n_layers : int
        Number of Transformer blocks.
    n_heads : int
        Attention heads per block.
    context : int
        Maximum sequence length.
    """

    vocab: int
    d_model: int
    n_layers: int
    n_heads: int
    context: int
