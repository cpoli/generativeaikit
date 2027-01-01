"""Head reshaping, masks and the softmax core shared by every attention variant."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "Rng",
    "as_generator",
    "attend",
    "attention_mask",
    "merge_heads",
    "mlp_width_for",
    "probabilities",
    "split_heads",
]

Rng = np.random.Generator | int
Array = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def as_generator(rng: Rng = DEFAULT_SEED) -> np.random.Generator:
    """Return ``rng`` itself, or ``default_rng(rng)`` for an integer seed.

    Parameters
    ----------
    rng : numpy.random.Generator or int
        A generator or a seed.

    Returns
    -------
    numpy.random.Generator
        The generator to draw from.

    Raises
    ------
    TypeError
        ``rng`` is neither a :class:`numpy.random.Generator` nor an integer.

    Examples
    --------
    >>> int(as_generator(0).integers(10)) == int(as_generator(0).integers(10))
    True
    """
    if isinstance(rng, np.random.Generator):
        return rng
    _validation.seed(rng)
    return np.random.default_rng(rng)


def split_heads(x: nn.Tensor, n_heads: int) -> nn.Tensor:
    """Split the last axis into heads, ``(B, T, H * d)`` to ``(B, H, T, d)``.

    Parameters
    ----------
    x : generativeaikit.neural.Tensor
        ``(B, T, H * d)``.
    n_heads : int
        The number of heads ``H``, which must divide the last axis.

    Returns
    -------
    generativeaikit.neural.Tensor
        ``(B, H, T, d)``.

    Examples
    --------
    >>> split_heads(nn.Tensor(np.zeros((2, 3, 8))), 4).shape
    (2, 4, 3, 2)
    """
    B, T, D = x.shape
    return x.reshape(B, T, n_heads, D // n_heads).transpose(0, 2, 1, 3)


def merge_heads(x: nn.Tensor) -> nn.Tensor:
    """Join the heads, ``(B, H, T, d)`` to ``(B, T, H * d)``; undoes :func:`split_heads`.

    Parameters
    ----------
    x : generativeaikit.neural.Tensor
        ``(B, H, T, d)``.

    Returns
    -------
    generativeaikit.neural.Tensor
        ``(B, T, H * d)``.

    Examples
    --------
    >>> merge_heads(nn.Tensor(np.zeros((2, 4, 3, 2)))).shape
    (2, 3, 8)
    """
    B, H, T, d = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * d)


def attention_mask(
    T: int, offset: int, causal: bool, mask: npt.ArrayLike | None
) -> BoolArray | None:
    """The ``(T, offset + T)`` blocking mask of ``T`` new queries after ``offset`` cached keys.

    ``True`` blocks a query-key pair. The causal part hides keys after each query; a
    user ``mask`` (broadcasting to ``(B, H, T, S)``) is OR-ed in.

    Parameters
    ----------
    T : int
        The number of new queries.
    offset : int
        The number of cached keys before them.
    causal : bool
        Hide the keys after each query.
    mask : array_like of bool or None
        A further mask, broadcasting to ``(B, H, T, offset + T)``.

    Returns
    -------
    numpy.ndarray or None
        The combined mask, ``None`` when nothing is blocked.

    Examples
    --------
    >>> attention_mask(2, 1, True, None).astype(int)
    array([[0, 0, 1],
           [0, 0, 0]])
    >>> attention_mask(2, 0, False, None) is None
    True
    """
    S = offset + T
    full: BoolArray | None = None
    if causal:
        full = np.arange(S)[None, :] > (offset + np.arange(T))[:, None]
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        full = m if full is None else full | m
    return full


def attend(
    q: nn.Tensor,
    k: nn.Tensor,
    v: nn.Tensor,
    mask: npt.ArrayLike | None = None,
    bias: nn.Tensor | npt.ArrayLike | None = None,
) -> nn.Tensor:
    """``softmax(q k^T / sqrt(d) + bias, masked) v`` over the last two axes.

    Without ``bias`` this is the fused
    :func:`~generativeaikit.neural.scaled_dot_product_attention`; with one (ALiBi slopes,
    relative-position logits) it is built from differentiable primitives.

    Parameters
    ----------
    q, k, v : generativeaikit.neural.Tensor
        ``(..., T, d)``, ``(..., S, d)`` and ``(..., S, d_v)``.
    mask : array_like of bool, optional
        ``True`` blocks a pair; every query must keep one key.
    bias : generativeaikit.neural.Tensor or array_like, optional
        Added to the scaled logits, broadcasting to ``(..., T, S)``.

    Returns
    -------
    generativeaikit.neural.Tensor
        ``(..., T, d_v)``, the attention-weighted values.

    References
    ----------
    A. Vaswani et al., "Attention is all you need", *NeurIPS*, 2017, eq. 1.

    Examples
    --------
    >>> q = k = v = nn.Tensor(np.eye(2)[None])
    >>> np.allclose(attend(q, k, v, bias=np.zeros((2, 2))).data, attend(q, k, v).data)
    True
    """
    if bias is None:
        return nn.scaled_dot_product_attention(q, k, v, mask)
    nd = k.ndim
    axes = (*range(nd - 2), nd - 1, nd - 2)
    scores = (q @ k.transpose(*axes)) * (1.0 / np.sqrt(q.shape[-1])) + bias
    if mask is not None:
        scores = nn.masked_fill(scores, np.broadcast_to(mask, scores.shape), -np.inf)
    out: nn.Tensor = nn.softmax(scores) @ v
    return out


def probabilities(
    q: Array, k: Array, mask: npt.ArrayLike | None = None, bias: npt.ArrayLike | None = None
) -> Array:
    """The attention weights ``softmax(q k^T / sqrt(d) + bias)`` as an array, for plots.

    Parameters
    ----------
    q : numpy.ndarray
        ``(..., T, d)`` queries.
    k : numpy.ndarray
        ``(..., S, d)`` keys.
    mask : array_like of bool, optional
        Broadcasts to ``(..., T, S)``; ``True`` blocks a pair. Every query must keep one key.
    bias : array_like of float, optional
        Added to the scaled logits, broadcasting to ``(..., T, S)``.

    Returns
    -------
    numpy.ndarray
        ``(..., T, S)``; the weights of each query sum to 1.

    Examples
    --------
    >>> p = probabilities(np.zeros((1, 3, 2)), np.zeros((1, 3, 2)), np.triu(np.ones((3, 3)), 1))
    >>> p[0, 2]
    array([0.33333333, 0.33333333, 0.33333333])
    """
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if bias is not None:
        s = s + np.asarray(bias)
    if mask is not None:
        s = np.where(np.asarray(mask, dtype=bool), -np.inf, s)
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    p: Array = e / e.sum(axis=-1, keepdims=True)
    return p


def mlp_width_for(build: Callable[[int], nn.Module], target: int) -> int:
    """The MLP width that brings ``build(width)`` closest to ``target`` parameters.

    Parameter counts are affine in the width, so two builds give the slope; this keeps
    comparisons such as MHA against MQA at equal parameter counts.

    Parameters
    ----------
    build : callable
        ``build(width)`` returns a :class:`~generativeaikit.neural.Module`.
    target : int
        The number of parameters to match.

    Returns
    -------
    int
        The width, at least 1.

    Examples
    --------
    >>> mlp_width_for(lambda h: nn.Linear(4, h), 50)
    10
    """
    _validation.integer(target, "target", minimum=1)
    a, b = build(1).num_parameters(), build(2).num_parameters()
    return max(1, round(1 + (target - a) / (b - a)))
