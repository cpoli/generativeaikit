"""Attention sinks: the first token soaks up attention, and streaming must keep it.

Softmax weights must sum to one, so a head with nothing to read parks its mass on a
token every query can see: the first. Evicting that token from a sliding-window cache
breaks the model; keeping a few "sink" tokens beside the window repairs it.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _checkpoints, _validation
from generativeaikit.attention.core.base import SinkProfile
from generativeaikit.attention.systems.transformer import TransformerLM
from generativeaikit.attention.utils.heads import BoolArray

__all__ = ["SINK_MODEL", "SINK_STEPS", "sink_mass", "sink_model", "streaming_mask", "with_start"]

SINK_MODEL = {"d_model": 40, "n_layers": 4, "n_heads": 4, "context": 64}
"""The shape of the bundled sink model; 4 layers of width 40, 4 heads, 64 positions."""

SINK_STEPS = 3000
"""Training steps of the bundled sink model (``scripts/checkpoints/attention.py``)."""


def streaming_mask(n: int, window: int, sinks: int = 0) -> BoolArray:
    """The causal ``(n, n)`` mask of a sliding window of ``window`` keys plus ``sinks`` first keys.

    ``True`` blocks a pair, as for :func:`~generativeaikit.attention.sliding_window_mask`.

    Parameters
    ----------
    n : int
        The sequence length.
    window : int
        The number of most recent keys each query sees, itself included.
    sinks : int
        The number of first tokens that stay visible (default 0).

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` booleans, queries in rows; ``True`` blocks a pair.

    References
    ----------
    G. Xiao, Y. Tian, B. Chen, S. Han and M. Lewis, "Efficient streaming language models
    with attention sinks", arXiv:2309.17453, 2023 (*ICLR* 2024), sec. 3.2.

    Examples
    --------
    >>> (~streaming_mask(4, 2, sinks=1)).astype(int)
    array([[1, 0, 0, 0],
           [1, 1, 0, 0],
           [1, 1, 1, 0],
           [1, 0, 1, 1]])
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(window, "window", minimum=1)
    _validation.integer(sinks, "sinks", minimum=0)
    i, j = np.arange(n)[:, None], np.arange(n)[None, :]
    allowed = ((i - j < window) | (j < sinks)) & (j <= i)
    return ~allowed


def sink_mass(model: TransformerLM, ids: npt.ArrayLike, start: int = 4) -> SinkProfile:
    """The mean attention weight on token 0 per layer and head, over queries from ``start``.

    ``uniform`` is the same average for attention spread evenly over the visible keys,
    ``mean(1 / (i + 1))``: a head well above it is a sink.

    Parameters
    ----------
    model : generativeaikit.attention.TransformerLM
        The model to measure.
    ids : array_like of int
        ``(B, T)`` tokens.
    start : int
        The first query averaged (default 4); the earliest queries see so few keys that
        their weight on token 0 is large anyway.

    Returns
    -------
    generativeaikit.attention.SinkProfile
        The mass per layer and head, and the uniform reference.

    Raises
    ------
    ValueError
        ``start`` is not below ``T``.

    Examples
    --------
    >>> lm = TransformerLM(5, 8, 1, 2, context=8)
    >>> r = sink_mass(lm, np.zeros((1, 8), dtype=int), start=2)
    >>> r.mass.shape, round(r.uniform, 3)
    ((1, 2), 0.203)
    """
    t = np.asarray(ids)
    T = t.shape[1]
    _validation.integer(start, "start", minimum=0)
    if start >= T:
        raise ValueError(f"start {start} leaves no queries in a length-{T} sequence")
    maps = model.attention_maps(t)  # (L, B, H, T, T)
    mass = maps[:, :, :, start:, 0].mean(axis=(1, 3))
    uniform = float(np.mean(1.0 / (np.arange(start, T) + 1)))
    return SinkProfile(mass, uniform)


def with_start(x: npt.ArrayLike, start: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Inputs and targets of next-token windows that open with a fixed start token.

    The input is ``start`` followed by ``x[:, :-1]`` and the target is ``x``, so every
    position, the first included, predicts a character. A token that opens every
    sequence is what a sink head learns to park on (Xiao et al. 2023, sec. 3.3).

    Parameters
    ----------
    x : array_like of int
        ``(B, T)`` windows of tokens.
    start : int
        The id of the start token.

    Returns
    -------
    inputs : numpy.ndarray
        ``(B, T)``, each row opening with ``start``.
    targets : numpy.ndarray
        ``(B, T)``, equal to ``x``.

    Examples
    --------
    >>> with_start([[4, 5, 6]], start=9)
    (array([[9, 4, 5]]), array([[4, 5, 6]]))
    """
    t = np.asarray(x, np.int64)
    _validation.array(t, "x", ndim=2)
    inputs = np.concatenate([np.full((t.shape[0], 1), start, np.int64), t[:, :-1]], axis=1)
    return inputs, t


def sink_model() -> TransformerLM:
    """The bundled Shakespeare model of :data:`SINK_MODEL`, trained with a start token.

    Its vocabulary is the Shakespeare characters plus the start token, id
    ``vocab - 1``; see :func:`with_start`. Stored as float32, loaded as float64.

    Returns
    -------
    generativeaikit.attention.TransformerLM
        The trained model; no training or download happens.

    Examples
    --------
    >>> lm = sink_model()
    >>> lm.vocab, lm.num_parameters()
    (85, 84920)
    """
    data = _checkpoints.load("attention_sinks")
    state = {k: np.asarray(v, np.float64) for k, v in data.items() if not k.startswith("__")}
    lm = TransformerLM(
        state["tok.weight"].shape[0],
        SINK_MODEL["d_model"],
        SINK_MODEL["n_layers"],
        SINK_MODEL["n_heads"],
        SINK_MODEL["context"],
    )
    lm.load_state_dict(state)
    return lm
