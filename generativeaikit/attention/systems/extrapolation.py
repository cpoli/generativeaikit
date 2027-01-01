"""Train short, test long: the copy and recall tasks for comparing position schemes.

A model trained on sequences of one length and evaluated on longer ones shows whether
its position scheme generalizes beyond the positions it saw (Press et al. 2022).
"""

from __future__ import annotations

import functools

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, datasets
from generativeaikit import neural as nn
from generativeaikit.attention.systems.positions import (
    ALiBiAttention,
    RelativeAttention,
    RotaryAttention,
)
from generativeaikit.attention.systems.transformer import AttentionFactory, TransformerLM, task_loss
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["POSITION_SCHEMES", "TASK_VOCAB", "fit_task", "position_model", "task_batch"]

TASK_VOCAB = {"copy": 9, "recall": 16}
"""The vocabulary size of each task; copy has 8 symbols and a separator, recall 8 keys, 8 values."""

POSITION_SCHEMES: dict[str, tuple[AttentionFactory | None, str]] = {
    "learned": (None, "learned"),
    "sinusoidal": (None, "sinusoidal"),
    "relative": (functools.partial(RelativeAttention, max_distance=8), "none"),
    "rope": (RotaryAttention, "none"),
    "alibi": (ALiBiAttention, "none"),
    "nope": (None, "none"),
}
"""Each scheme's attention layer (``None`` for multi-head attention) and absolute positions."""


def _kind(kind: str) -> None:
    if kind not in TASK_VOCAB:
        raise ValueError(f"kind must be one of {tuple(TASK_VOCAB)}, not {kind!r}")


def task_batch(
    kind: str, n: int, length: int, seed: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Tokens and scored-target mask of ``n`` copy or recall sequences.

    ``"copy"`` repeats ``length`` symbols after a separator. ``"recall"`` lists
    ``length`` key-value pairs and queries the most recent key, so the answer sits a
    fixed distance back: a relative lookup that a position scheme can carry to longer
    lists.

    Parameters
    ----------
    kind : {"copy", "recall"}
        The task.
    n : int
        The number of sequences.
    length : int
        The number of symbols to copy, or of key-value pairs.
    seed : int
        The seed of the random tokens.

    Returns
    -------
    tokens : numpy.ndarray
        ``(n, 2 * length + 1)`` token ids for ``"copy"``, ``(n, 2 * length + 2)`` for
        ``"recall"``.
    mask : numpy.ndarray
        The same shape, ``True`` at the answer tokens, the ones that are scored.

    Raises
    ------
    ValueError
        ``kind`` is unknown.

    Examples
    --------
    >>> tokens, mask = task_batch("recall", 2, 4, seed=0)
    >>> tokens.shape, int(mask.sum())
    ((2, 10), 2)
    """
    _kind(kind)
    _validation.integer(length, "length", minimum=1)
    if kind == "copy":
        t = datasets.sequence_task("copy", n, length, 8, seed)
        return np.asarray(t.tokens, np.int64), np.asarray(t.mask, bool)
    r = datasets.associative_recall(n, length, 8, 8, seed, query_index=length - 1)
    return np.asarray(r.tokens, np.int64), np.asarray(r.mask, bool)


def position_model(
    scheme: str,
    kind: str,
    d_model: int = 32,
    n_layers: int = 2,
    n_heads: int = 4,
    context: int = 64,
    seed: int = DEFAULT_SEED,
) -> TransformerLM:
    """A :class:`~generativeaikit.attention.TransformerLM` for ``kind`` with one of
    :data:`POSITION_SCHEMES`.

    Parameters
    ----------
    scheme : str
        A key of :data:`POSITION_SCHEMES`: ``"learned"``, ``"sinusoidal"``, ``"relative"``,
        ``"rope"``, ``"alibi"`` or ``"nope"`` (no position information).
    kind : {"copy", "recall"}
        The task, which sets the vocabulary.
    d_model : int
        The model width (default 32).
    n_layers : int
        The number of blocks (default 2).
    n_heads : int
        The number of attention heads (default 4).
    context : int
        The longest input with learned positions (default 64); the other schemes ignore it.
    seed : int
        The seed of the initial weights.

    Returns
    -------
    generativeaikit.attention.TransformerLM
        The untrained model.

    Raises
    ------
    ValueError
        ``scheme`` or ``kind`` is unknown.

    Examples
    --------
    >>> type(position_model("rope", "copy").blocks[0].attn).__name__
    'RotaryAttention'
    """
    if scheme not in POSITION_SCHEMES:
        raise ValueError(f"scheme must be one of {tuple(POSITION_SCHEMES)}, not {scheme!r}")
    _kind(kind)
    attention, positions = POSITION_SCHEMES[scheme]
    return TransformerLM(
        TASK_VOCAB[kind],
        d_model,
        n_layers,
        n_heads,
        context,
        seed=seed,
        attention=attention,
        positions=positions,
    )


def fit_task(
    model: nn.Module,
    kind: str,
    length: int,
    steps: int,
    seed: int = DEFAULT_SEED,
    batch: int = 32,
    lr: float = 3e-3,
) -> nn.TrainResult:
    """Train ``model`` with Adam on fresh batches of :func:`task_batch`.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        A model from tokens ``(B, T)`` to logits ``(B, T, vocab)``, updated in place.
    kind : {"copy", "recall"}
        The task.
    length : int
        The number of symbols to copy, or of key-value pairs.
    steps : int
        The number of Adam steps.
    seed : int
        The seed of the batches.
    batch : int
        Sequences per step (default 32).
    lr : float
        The learning rate (default 0.003).

    Returns
    -------
    generativeaikit.neural.TrainResult
        The loss at each step.

    Raises
    ------
    ValueError
        ``kind`` is unknown.

    Examples
    --------
    >>> lm = position_model("alibi", "recall", d_model=8, n_layers=1, n_heads=2)
    >>> fit_task(lm, "recall", 2, steps=3).losses.shape
    (3,)
    """
    _kind(kind)

    def batches(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return task_batch(kind, batch, length, int(rng.integers(1 << 30)))

    def loss(m: nn.Module, b: tuple[np.ndarray, np.ndarray]) -> nn.Tensor:
        return task_loss(m, *b)

    opt = nn.Adam(model.parameters(), lr=lr)
    return nn.train(model, batches, loss, opt, steps=steps, seed=seed, log_every=10**9)
