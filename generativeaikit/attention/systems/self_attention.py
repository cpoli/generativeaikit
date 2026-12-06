"""The skeleton every drop-in replacement for :class:`~generativeaikit.neural.CausalSelfAttention`
shares.

A subclass supplies queries, keys and values (and optionally an additive logit bias or
an extra mask); the base class handles the cache offset, the causal mask, the softmax
and the output projection, and exposes the attention weights for plots.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.utils.heads import (
    Array,
    BoolArray,
    Rng,
    as_generator,
    attend,
    attention_mask,
    merge_heads,
    probabilities,
    split_heads,
)
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["SelfAttention", "attention_probs"]


class SelfAttention(nn.Module):
    """Multi-head self-attention with the call signature of ``neural.CausalSelfAttention``.

    ``SelfAttention(d_model, n_heads, rng, bias, causal)(x, mask=None, kv_cache=None)``.
    On its own it is standard multi-head attention with a packed query-key-value
    projection; the variants in this subpackage override :meth:`project`,
    :meth:`logit_bias` or :meth:`extra_mask`.

    Parameters
    ----------
    d_model : int
        The model width; must be divisible by ``n_heads``.
    n_heads : int
    rng : numpy.random.Generator or int
    bias : bool
        Biases on the projections.
    causal : bool
        Hide later keys from each query.

    References
    ----------
    A. Vaswani et al., "Attention is all you need", *NeurIPS*, 2017, sec. 3.2.2.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> SelfAttention(8, 2, rng=0)(nn.Tensor(np.zeros((1, 5, 8)))).shape
    (1, 5, 8)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
    ) -> None:
        super().__init__()
        _validation.integer(d_model, "d_model", minimum=1)
        _validation.integer(n_heads, "n_heads", minimum=1)
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.gen = as_generator(rng)
        self.d_model, self.n_heads, self.causal = d_model, n_heads, causal
        self.head_dim = d_model // n_heads
        self._init_projections(bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias, rng=self.gen)

    def _init_projections(self, bias: bool) -> None:
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=bias, rng=self.gen)

    def project(
        self, x: nn.Tensor, kv_cache: nn.KVCache | None
    ) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        """Queries ``(B, H, T, d)`` and all keys and values ``(B, H, S, d)``, cache included."""
        q, k, v = (split_heads(t, self.n_heads) for t in self._split_qkv(x))
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)
        return q, k, v

    def _split_qkv(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        D = self.d_model
        qkv = self.qkv(x)
        return qkv[..., :D], qkv[..., D : 2 * D], qkv[..., 2 * D :]

    def logit_bias(self, q: nn.Tensor, offset: int, S: int) -> nn.Tensor | Array | None:
        """An additive bias on the scaled logits, broadcasting to ``(B, H, T, S)``."""
        return None

    def extra_mask(self, T: int, offset: int) -> BoolArray | None:
        """A pattern OR-ed into the mask, shape ``(T, offset + T)``; ``True`` blocks."""
        return None

    def new_cache(self) -> nn.KVCache:
        """An empty cache of the kind this layer stores."""
        return nn.KVCache()

    def _mask(self, T: int, offset: int, mask: npt.ArrayLike | None) -> BoolArray | None:
        full = attention_mask(T, offset, self.causal, mask)
        extra = self.extra_mask(T, offset)
        if extra is None:
            return full
        return extra if full is None else full | extra

    def _check(self, x: nn.Tensor) -> None:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected input (B, T, {self.d_model}), not {x.shape}")

    def forward(
        self,
        x: nn.Tensor,
        mask: npt.ArrayLike | None = None,
        kv_cache: nn.KVCache | None = None,
    ) -> nn.Tensor:
        """Attend over ``x`` of shape ``(B, T, d_model)``."""
        self._check(x)
        T = x.shape[1]
        offset = 0 if kv_cache is None else kv_cache.length
        q, k, v = self.project(x, kv_cache)
        S = k.shape[-2]
        y = attend(q, k, v, self._mask(T, offset, mask), self.logit_bias(q, offset, S))
        out: nn.Tensor = self.proj(merge_heads(y))
        return out

    def probs(self, x: nn.Tensor, mask: npt.ArrayLike | None = None) -> Array:
        """The attention weights ``(B, H, T, T)`` over ``x`` (no cache)."""
        self._check(x)
        with nn.no_grad():
            q, k, _ = self.project(x, None)
            bias = self.logit_bias(q, 0, x.shape[1])
        b = bias.data if isinstance(bias, nn.Tensor) else bias
        return probabilities(q.data, k.data, self._mask(x.shape[1], 0, mask), b)


def attention_probs(attn: nn.Module, x: nn.Tensor, mask: npt.ArrayLike | None = None) -> Array:
    """The attention weights ``(B, H, T, T)`` of a self-attention layer on ``x``.

    Works for :class:`~generativeaikit.neural.CausalSelfAttention` and every
    :class:`SelfAttention`.

    Raises
    ------
    TypeError
        ``attn`` is neither.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> p = attention_probs(nn.CausalSelfAttention(4, 2, rng=0), nn.Tensor(np.ones((1, 3, 4))))
    >>> p.shape, np.allclose(p.sum(-1), 1)
    ((1, 2, 3, 3), True)
    """
    if isinstance(attn, SelfAttention):
        return attn.probs(x, mask)
    if not isinstance(attn, nn.CausalSelfAttention):
        raise TypeError(f"expected a self-attention layer, not {type(attn).__name__}")
    B, T, D = x.shape
    H = attn.n_heads
    with nn.no_grad():
        qkv = attn.qkv(x).data.reshape(B, T, 3, H, D // H)
    q, k = (np.swapaxes(qkv[:, :, i], 1, 2) for i in range(2))
    return probabilities(q, k, attention_mask(T, 0, attn.causal, mask))
