"""Helpers around :class:`generativeaikit.neural.TinyGPT`: freezing, prefix forwards and greedy
decoding."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import IntArray

Hook = Callable[[int, nn.Tensor], nn.Tensor]
M = TypeVar("M", bound=nn.Module)


def freeze(module: M) -> M:
    """Stop gradients into every parameter of ``module`` and return it.

    The module is changed in place.

    Parameters
    ----------
    module : Module
        The module to freeze.

    Returns
    -------
    Module
        The same object, so that the call can be used inside an expression.
    """
    for p in module.parameters():
        p.requires_grad = False
    return module


def trainable(module: nn.Module) -> list[nn.Tensor]:
    """The parameters of ``module`` that still take gradients.

    Parameters
    ----------
    module : Module
        The module to inspect.

    Returns
    -------
    list of Tensor
        Its parameters with ``requires_grad`` set, ready to pass to an optimizer.
    """
    return [p for p in module.parameters() if p.requires_grad]


def lm_forward(
    lm: nn.TinyGPT,
    ids: IntArray,
    prefix: nn.Tensor | None = None,
    before_block: Hook | None = None,
) -> nn.Tensor:
    """``(B, T, vocab)`` logits of ``lm`` at ``ids``, after optional ``(B, P, d)`` prefix tokens.

    This repeats :meth:`generativeaikit.neural.TinyGPT.forward` from its sub-modules, so that soft
    prefix tokens can sit in front of the word embeddings and ``before_block(i, x)`` can
    change the residual stream before block ``i``. The words keep positions ``0 .. T-1``
    and the prefix gets no position embedding, so a language model that only ever saw
    captions from position 0 still sees them there.

    Parameters
    ----------
    lm : TinyGPT
        The language model.
    ids : numpy.ndarray
        ``(B, T)`` word ids, with ``T`` at most the context of ``lm``.
    prefix : Tensor, optional
        ``(B, P, d)`` vectors placed before the word embeddings; they do not count towards
        the context.
    before_block : callable, optional
        ``before_block(i, x)`` returns the residual stream to feed to block ``i``.

    Returns
    -------
    Tensor
        ``(B, T, vocab)`` logits at the word positions; those of the prefix are dropped.

    Raises
    ------
    ValueError
        ``T`` exceeds the context.
    """
    n_pos = np.asarray(ids).shape[1]
    if n_pos > lm.config.context:
        raise ValueError(f"{n_pos} positions exceed the context {lm.config.context}")
    where = np.arange(n_pos)
    x = lm.tok(ids) + (lm._pos_table[where] if lm.pos is None else lm.pos(where))
    if prefix is not None:
        x = nn.concat([prefix, x], axis=1)
    for i, block in enumerate(lm.blocks):
        if before_block is not None:
            x = before_block(i, x)
        x = block(x, None, None)
    if prefix is not None:
        x = nn.getitem(x, (slice(None), slice(prefix.shape[1], None)))
    x = lm.ln_f(x)
    if lm.head is None:
        return nn.linear(x, lm.tok.weight.transpose())
    out: nn.Tensor = lm.head(x)
    return out


def greedy(logits_fn: Callable[[IntArray], nn.Tensor], start: IntArray, steps: int) -> IntArray:
    """Extend sequences by their most likely next token, recomputing the logits at every step.

    Parameters
    ----------
    logits_fn : callable
        Maps ``(B, T)`` ids to ``(B, T, vocab)`` logits.
    start : numpy.ndarray
        ``(B, T0)`` ids to continue.
    steps : int
        Number of tokens to add.

    Returns
    -------
    numpy.ndarray
        ``(B, T0 + steps)`` ids: ``start`` followed by the new tokens.
    """
    _validation.integer(steps, "steps", 1)
    ids = np.asarray(start, dtype=np.int64)
    with nn.no_grad():
        for _ in range(steps):
            nxt = np.argmax(logits_fn(ids).data[:, -1], axis=-1)
            ids = np.concatenate([ids, nxt[:, None]], axis=1)
    return ids
