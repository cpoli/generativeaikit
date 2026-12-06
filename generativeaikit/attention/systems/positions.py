"""Where a token sits: relative-position logits, rotary embeddings, linear biases, interpolation.

Each scheme is a drop-in replacement for :class:`~generativeaikit.neural.CausalSelfAttention`
(build it inside :class:`~generativeaikit.attention.TransformerLM` with ``positions="none"``);
the absolute sinusoidal baseline lives in the embedding of that model instead.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.systems.self_attention import SelfAttention
from generativeaikit.attention.utils.heads import Array, Rng, split_heads
from generativeaikit.constants import DEFAULT_SEED

IntArray = npt.NDArray[np.int64]

__all__ = [
    "ALiBiAttention",
    "RelativeAttention",
    "RotaryAttention",
    "alibi_slopes",
    "apply_rotary",
    "relative_buckets",
    "rotary_angles",
]


def relative_buckets(T: int, S: int, offset: int, max_distance: int) -> IntArray:
    """Indices ``clip(j - i, -k, k) + k`` of the ``(T, S)`` query-key pairs (Shaw et al.).

    Query ``i`` sits at position ``offset + i``.

    Examples
    --------
    >>> relative_buckets(2, 3, 1, max_distance=1)
    array([[0, 1, 2],
           [0, 0, 1]])
    """
    i = offset + np.arange(T)[:, None]
    j = np.arange(S)[None, :]
    out: IntArray = np.clip(j - i, -max_distance, max_distance) + max_distance
    return out


class RelativeAttention(SelfAttention):
    """Self-attention with learned relative-position key embeddings (Shaw et al. 2018).

    The logit of query ``i`` and key ``j`` gains ``q_i . a_{clip(j - i, -k, k)} / sqrt(d)``,
    with ``2k + 1`` embeddings shared by every head; distances past ``k`` share one
    vector, so the model never meets an unseen offset however long the input.

    Parameters
    ----------
    d_model, n_heads, rng, bias, causal
        As for :class:`~generativeaikit.attention.SelfAttention`.
    max_distance : int
        The clipping distance ``k``.

    References
    ----------
    P. Shaw, J. Uszkoreit and A. Vaswani, "Self-attention with relative position
    representations", *NAACL*, 2018, eq. 5.

    Examples
    --------
    >>> attn = RelativeAttention(8, 2, rng=0, max_distance=3)
    >>> attn.rel.weight.shape
    (7, 4)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
        *,
        max_distance: int = 8,
    ) -> None:
        super().__init__(d_model, n_heads, rng, bias, causal)
        _validation.integer(max_distance, "max_distance", minimum=1)
        self.max_distance = max_distance
        self.rel = nn.Embedding(2 * max_distance + 1, self.head_dim, rng=self.gen)

    def logit_bias(self, q: nn.Tensor, offset: int, S: int) -> nn.Tensor:
        """``q_i . a_{j - i} / sqrt(d)`` of shape ``(B, H, T, S)``."""
        B, H, T, d = q.shape
        a = self.rel(relative_buckets(T, S, offset, self.max_distance))  # (T, S, d)
        qt = q.transpose(2, 0, 1, 3).reshape(T, B * H, d)
        scores = (qt @ a.transpose(0, 2, 1)).reshape(T, B, H, S).transpose(1, 2, 0, 3)
        out: nn.Tensor = scores * (1.0 / np.sqrt(d))
        return out


def rotary_angles(positions: npt.ArrayLike, dim: int, base: float = 10000.0) -> tuple[Array, Array]:
    """``cos`` and ``sin`` of the angles ``p * base^(-2i/dim)``, each ``(len(positions), dim/2)``.

    Raises
    ------
    ValueError
        ``dim`` is odd.

    Examples
    --------
    >>> cos, sin = rotary_angles(np.array([0.0, 1.0]), 4, base=1.0)
    >>> np.allclose(sin, np.sin(1.0) * np.array([[0, 0], [1, 1]]))
    True
    """
    _validation.integer(dim, "dim", minimum=2)
    if dim % 2:
        raise ValueError(f"rotary embeddings need an even head dimension, not {dim}")
    _validation.positive(base, "base")
    inv = base ** (-np.arange(0, dim, 2) / dim)
    theta = np.asarray(positions, dtype=float)[:, None] * inv[None, :]
    return np.cos(theta), np.sin(theta)


def apply_rotary(x: nn.Tensor, positions: npt.ArrayLike, base: float = 10000.0) -> nn.Tensor:
    """Rotate each pair ``(x_i, x_{i + d/2})`` of ``x`` ``(..., T, d)`` by its angle.

    Rotations compose, so ``apply_rotary(q, m) . apply_rotary(k, n)`` depends on
    ``m - n`` only: the relative property behind RoPE.

    References
    ----------
    J. Su et al., "RoFormer: enhanced transformer with rotary position embedding",
    *Neurocomputing*, 568, 2024, eq. 34 (arXiv 2021).

    Examples
    --------
    >>> x = nn.Tensor(np.ones((1, 4)))
    >>> np.allclose(apply_rotary(x, np.array([0.0])).data, 1.0)
    True
    """
    d = x.shape[-1]
    cos, sin = rotary_angles(positions, d, base)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return nn.concat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


class RotaryAttention(SelfAttention):
    """Self-attention with rotary position embeddings on queries and keys (Su et al. 2021).

    With ``scale > 1`` the positions are divided by ``scale`` before rotating: position
    interpolation, which squeezes a longer input into the angles seen in training.

    Parameters
    ----------
    d_model, n_heads, rng, bias, causal
        As for :class:`~generativeaikit.attention.SelfAttention`; the head dimension must be even.
    base : float
        The wavelength base of the rotation frequencies.
    scale : float
        The position-interpolation factor ``L' / L`` (1 for plain RoPE).

    References
    ----------
    J. Su et al., "RoFormer: enhanced transformer with rotary position embedding", 2021.
    S. Chen et al., "Extending context window of large language models via positional
    interpolation", arXiv:2306.15595, 2023.

    Examples
    --------
    >>> RotaryAttention(8, 2, rng=0, scale=2.0)(nn.Tensor(np.zeros((1, 3, 8)))).shape
    (1, 3, 8)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
        *,
        base: float = 10000.0,
        scale: float = 1.0,
    ) -> None:
        super().__init__(d_model, n_heads, rng, bias, causal)
        _validation.positive(scale, "scale")
        rotary_angles(np.zeros(1), self.head_dim, base)  # validates
        self.base, self.scale = base, scale

    def project(
        self, x: nn.Tensor, kv_cache: nn.KVCache | None
    ) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        """Rotated queries and keys; the cache stores keys already rotated."""
        offset = 0 if kv_cache is None else kv_cache.length
        q, k, v = (split_heads(t, self.n_heads) for t in self._split_qkv(x))
        where = (offset + np.arange(x.shape[1])) / self.scale
        q, k = apply_rotary(q, where, self.base), apply_rotary(k, where, self.base)
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)
        return q, k, v


def alibi_slopes(n_heads: int) -> Array:
    """The geometric ALiBi head slopes ``2^(-8 (h + 1) / H)``.

    For a head count that is not a power of two, the slopes of the nearest lower power
    are followed by every other slope of the next power, as in the paper's code.

    References
    ----------
    O. Press, N. A. Smith and M. Lewis, "Train short, test long: attention with linear
    biases enables input length extrapolation", *ICLR*, 2022, sec. 3.

    Examples
    --------
    >>> alibi_slopes(4).tolist()
    [0.25, 0.0625, 0.015625, 0.00390625]
    >>> alibi_slopes(3).tolist()
    [0.0625, 0.00390625, 0.25]
    """
    _validation.integer(n_heads, "n_heads", minimum=1)

    def power(n: int) -> Array:
        return np.asarray(2.0 ** (-8.0 * np.arange(1, n + 1) / n))

    p = 2 ** int(np.floor(np.log2(n_heads)))
    if p == n_heads:
        return power(n_heads)
    return np.concatenate([power(p), power(2 * p)[0::2][: n_heads - p]])


class ALiBiAttention(SelfAttention):
    """Self-attention with a per-head linear distance penalty and no position embedding.

    The logit of query ``i`` and key ``j`` gains ``-m_h (i - j)`` (``-m_h |i - j|`` when not
    causal), with the slopes of :func:`alibi_slopes`.

    References
    ----------
    O. Press, N. A. Smith and M. Lewis, "Train short, test long: attention with linear
    biases enables input length extrapolation", *ICLR*, 2022.

    Examples
    --------
    >>> ALiBiAttention(8, 4, rng=0).slopes.tolist()
    [0.25, 0.0625, 0.015625, 0.00390625]
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
    ) -> None:
        super().__init__(d_model, n_heads, rng, bias, causal)
        self.slopes = alibi_slopes(n_heads)

    def logit_bias(self, q: nn.Tensor, offset: int, S: int) -> Array:
        """``-m_h (i - j)``, shape ``(H, T, S)``."""
        T = q.shape[-2]
        dist = (offset + np.arange(T))[:, None] - np.arange(S)[None, :]
        if not self.causal:
            dist = np.abs(dist)
        out: Array = -self.slopes[:, None, None] * dist[None]
        return out
