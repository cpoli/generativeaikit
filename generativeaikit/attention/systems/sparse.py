"""Sparse attention patterns: strided and fixed (Child et al.), sliding windows with globals.

Every pattern is an ``(n, n)`` boolean mask in which ``True`` blocks a query-key pair,
the convention of :func:`~generativeaikit.neural.scaled_dot_product_attention`;
:class:`MaskedAttention` runs any of them as a drop-in self-attention layer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.attention.systems.self_attention import SelfAttention
from generativeaikit.attention.utils.heads import BoolArray, Rng
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "MaskedAttention",
    "density",
    "fixed_mask",
    "reachable",
    "sliding_window_mask",
    "strided_mask",
]

PARTS = ("both", "local", "stride")


def _grid(n: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    _validation.integer(n, "n", minimum=1)
    return np.arange(n)[:, None], np.arange(n)[None, :]


def _pick(local: BoolArray, other: BoolArray, part: str) -> BoolArray:
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, not {part!r}")
    allowed = {"both": local | other, "local": local, "stride": other}[part]
    return allowed


def strided_mask(n: int, stride: int, part: str = "both") -> BoolArray:
    """The causal strided pattern: the last ``stride`` keys plus every ``stride``-th key.

    ``part="local"`` or ``"stride"`` keeps one of the two heads of the factorization.

    Parameters
    ----------
    n : int
        The sequence length.
    stride : int
        The local width and the spacing of the distant keys.
    part : {"both", "local", "stride"}
        The union of the two heads (default), or one of them.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` booleans, queries in rows; ``True`` blocks a pair.

    Raises
    ------
    ValueError
        ``part`` is unknown.

    References
    ----------
    R. Child, S. Gray, A. Radford and I. Sutskever, "Generating long sequences with
    sparse transformers", arXiv:1904.10509, 2019, sec. 4.2.

    Examples
    --------
    >>> (~strided_mask(5, 2)).astype(int)
    array([[1, 0, 0, 0, 0],
           [1, 1, 0, 0, 0],
           [1, 1, 1, 0, 0],
           [0, 1, 1, 1, 0],
           [1, 0, 1, 1, 1]])
    """
    _validation.integer(stride, "stride", minimum=1)
    i, j = _grid(n)
    back = i - j
    allowed = _pick((back >= 0) & (back < stride), (back >= 0) & (back % stride == 0), part)
    return ~allowed


def fixed_mask(n: int, stride: int, c: int = 1, part: str = "both") -> BoolArray:
    """The causal fixed pattern: the query's own block plus the last ``c`` keys of every block.

    ``part="local"`` keeps the head that reads the block, ``"stride"`` the other one.

    Parameters
    ----------
    n : int
        The sequence length.
    stride : int
        The block length.
    c : int
        Keys kept at the end of each block (default 1), at most ``stride``.
    part : {"both", "local", "stride"}
        The union of the two heads (default), or one of them.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` booleans, queries in rows; ``True`` blocks a pair.

    Raises
    ------
    ValueError
        ``c`` exceeds ``stride``, or ``part`` is unknown.

    References
    ----------
    R. Child, S. Gray, A. Radford and I. Sutskever, "Generating long sequences with
    sparse transformers", arXiv:1904.10509, 2019, sec. 4.2.

    Examples
    --------
    >>> (~fixed_mask(4, 2)).astype(int)
    array([[1, 0, 0, 0],
           [1, 1, 0, 0],
           [0, 1, 1, 0],
           [0, 1, 1, 1]])
    """
    _validation.integer(stride, "stride", minimum=1)
    _validation.integer(c, "c", minimum=1)
    if c > stride:
        raise ValueError(f"c {c} must be at most stride {stride}")
    i, j = _grid(n)
    causal = j <= i
    allowed = _pick(
        causal & (i // stride == j // stride), causal & (j % stride >= stride - c), part
    )
    return ~allowed


def sliding_window_mask(
    n: int, window: int, global_positions: Sequence[int] = (), causal: bool = True
) -> BoolArray:
    """Each query sees keys fewer than ``window`` positions away; global positions see all.

    A global position attends to every key and every query attends to it (Longformer's
    symmetric global attention), within causality when ``causal``.

    Parameters
    ----------
    n : int
        The sequence length.
    window : int
        The reach of a query: 1 is itself only, 2 adds its neighbours.
    global_positions : sequence of int
        The global positions (default none).
    causal : bool
        Hide later keys from each query (default ``True``).

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` booleans, queries in rows; ``True`` blocks a pair.

    References
    ----------
    I. Beltagy, M. E. Peters and A. Cohan, "Longformer: the long-document transformer",
    arXiv:2004.05150, 2020, sec. 3.1.

    Examples
    --------
    >>> (~sliding_window_mask(4, 2, global_positions=[3])).astype(int)
    array([[1, 0, 0, 0],
           [1, 1, 0, 0],
           [0, 1, 1, 0],
           [1, 1, 1, 1]])
    """
    _validation.integer(window, "window", minimum=1)
    i, j = _grid(n)
    g = np.zeros(n, dtype=bool)
    g[list(global_positions)] = True
    allowed = (np.abs(i - j) < window) | g[:, None] | g[None, :]
    if causal:
        allowed &= j <= i
    out: BoolArray = ~allowed
    return out


def reachable(masks: Sequence[npt.ArrayLike]) -> BoolArray:
    """Which inputs can influence which outputs through a stack of layers with these masks.

    Entry ``[i, j]`` is ``True`` when a path of allowed pairs leads from input ``j`` to
    output ``i``, one hop per layer (first mask first); a factorized pattern with
    ``p`` heads reaches every earlier position in ``p`` layers.

    Parameters
    ----------
    masks : sequence of array_like of bool
        One ``(n, n)`` mask per layer; ``True`` blocks a pair.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` booleans, outputs in rows; ``True`` where a path exists.

    Raises
    ------
    ValueError
        ``masks`` is empty.

    Examples
    --------
    >>> m = strided_mask(9, 3, part="local"), strided_mask(9, 3, part="stride")
    >>> bool(reachable(m)[8, 0]), bool(reachable(m[:1])[8, 0])
    (True, False)
    """
    if not masks:
        raise ValueError("need at least one mask")
    reach: BoolArray | None = None
    for m in masks:
        allowed = ~np.asarray(m, dtype=bool)
        reach = allowed if reach is None else (allowed.astype(int) @ reach.astype(int)) > 0
    assert reach is not None
    return reach


def density(mask: npt.ArrayLike) -> float:
    """The fraction of causal pairs ``j <= i`` that the mask keeps.

    Parameters
    ----------
    mask : array_like of bool
        ``(n, n)``; ``True`` blocks a pair.

    Returns
    -------
    float
        Between 0 and 1; 1 is full causal attention.

    Examples
    --------
    >>> density(np.triu(np.ones((4, 4), dtype=bool), 1))
    1.0
    >>> density(strided_mask(4, 1, part="local"))
    0.4
    """
    m = np.asarray(mask, dtype=bool)
    lower = np.tril(np.ones(m.shape, dtype=bool))
    return int((~m & lower).sum()) / int(lower.sum())


class MaskedAttention(SelfAttention):
    """Self-attention restricted to a sparse pattern, a drop-in for ``CausalSelfAttention``.

    Parameters
    ----------
    d_model, n_heads, rng, bias, causal
        As for :class:`~generativeaikit.attention.SelfAttention`.
    pattern : callable
        ``pattern(n)`` returns the ``(n, n)`` blocking mask of a length-``n`` sequence, for
        instance ``functools.partial(strided_mask, stride=4)``. With a cache the rows of
        the new queries are used.

    Examples
    --------
    >>> import functools
    >>> from generativeaikit import neural as nn
    >>> window = functools.partial(sliding_window_mask, window=2)
    >>> attn = MaskedAttention(8, 2, rng=0, pattern=window)
    >>> p = attn.probs(nn.Tensor(np.ones((1, 4, 8))))
    >>> p[0, 0, 3].round(2).tolist()
    [0.0, 0.0, 0.5, 0.5]
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
        *,
        pattern: Callable[[int], npt.ArrayLike],
    ) -> None:
        super().__init__(d_model, n_heads, rng, bias, causal)
        if not callable(pattern):
            raise TypeError("pattern must be callable")
        self.pattern = pattern

    def extra_mask(self, T: int, offset: int) -> BoolArray:
        """Rows ``offset .. offset + T`` of ``pattern(offset + T)``.

        Parameters
        ----------
        T : int
            The number of queries.
        offset : int
            The number of cached tokens before them.

        Returns
        -------
        numpy.ndarray
            ``(T, offset + T)`` booleans; ``True`` blocks a pair.

        Raises
        ------
        ValueError
            ``pattern`` returns a mask of the wrong shape.
        """
        S = offset + T
        full = np.asarray(self.pattern(S), dtype=bool)
        if full.shape != (S, S):
            raise ValueError(f"pattern({S}) has shape {full.shape}, not {(S, S)}")
        return full[offset:]
