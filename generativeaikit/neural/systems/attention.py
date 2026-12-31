"""Causal multi-head self-attention with a KV cache, and the pre-LN Transformer block."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.core import ops
from generativeaikit.neural.core.tensor import Array, Tensor
from generativeaikit.neural.systems import functional as F
from generativeaikit.neural.systems.layers import MLP, Dropout, LayerNorm, Linear
from generativeaikit.neural.systems.module import Module
from generativeaikit.neural.utils import as_rng, recycled_empty

__all__ = ["CausalSelfAttention", "KVCache", "TransformerBlock", "sinusoidal_positions"]

Rng = np.random.Generator | int


def sinusoidal_positions(n: int, dim: int) -> Array:
    """Fixed position codes: ``PE[p, 2i] = sin(p / 10000^(2i/d))``, ``PE[p, 2i+1] = cos(.)``.

    Parameters
    ----------
    n : int
        Number of positions.
    dim : int
        Length of each position vector.

    Returns
    -------
    numpy.ndarray
        Encodings, of shape ``(n, dim)``.

    References
    ----------
    A. Vaswani et al., "Attention is all you need", *NeurIPS*, 2017, sec. 3.5.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.sinusoidal_positions(3, 4)[0]
    array([0., 1., 0., 1.])
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(dim, "dim", minimum=1)
    pos = np.arange(n)[:, None]
    i = np.arange(dim)[None, :]
    angle = pos / 10000.0 ** ((i - i % 2) / dim)
    out: Array = np.where(i % 2 == 0, np.sin(angle), np.cos(angle))
    return out


class KVCache:
    """The keys and values one attention layer has seen, for incremental decoding.

    Attributes
    ----------
    k, v : Tensor or None
        Shape ``(B, heads, length, head_dim)``, or ``None`` while empty.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.KVCache().length
    0
    """

    def __init__(self) -> None:
        self.k: Tensor | None = None
        self.v: Tensor | None = None

    @property
    def length(self) -> int:
        """The number of cached positions."""
        return 0 if self.k is None else self.k.shape[-2]

    def update(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Append the new positions and return all keys and values so far.

        Parameters
        ----------
        k, v : Tensor
            Keys and values of the new tokens, of shape ``(batch, heads, new, head_dim)``.

        Returns
        -------
        k, v : Tensor
            All keys and values so far, of shape ``(batch, heads, length, head_dim)``.
        """
        if self.k is None or self.v is None:
            self.k, self.v = k, v
        else:
            self.k = ops.concat([self.k, k], axis=-2)
            self.v = ops.concat([self.v, v], axis=-2)
        return self.k, self.v


class CausalSelfAttention(Module):
    """Multi-head self-attention in which position ``t`` sees only positions ``<= t``.

    Parameters
    ----------
    d_model : int
        The model width; must be divisible by ``n_heads``.
    n_heads : int
    rng : numpy.random.Generator or int
    bias : bool
        Biases on the query-key-value and output projections.
    causal : bool
        Apply the causal mask (turn off for an encoder).

    Notes
    -----
    ``forward(x, mask, kv_cache)``: ``mask`` (bool, broadcasting to
    ``(B, heads, T, S)``, ``True`` blocks) is combined with the causal mask. With a
    :class:`KVCache`, the ``T`` new positions are appended after the cached ones and
    attend to all of them, which gives the same output as recomputing the whole prefix.

    References
    ----------
    A. Vaswani et al., "Attention is all you need", *NeurIPS*, 2017, sec. 3.2.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.CausalSelfAttention(8, 2, rng=0)(nn.Tensor(np.zeros((1, 5, 8)))).shape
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
        gen = as_rng(rng)
        self.d_model, self.n_heads, self.causal = d_model, n_heads, causal
        self.qkv = Linear(d_model, 3 * d_model, bias=bias, rng=gen)
        self.proj = Linear(d_model, d_model, bias=bias, rng=gen)

    def forward(
        self,
        x: Tensor,
        mask: npt.ArrayLike | None = None,
        kv_cache: KVCache | None = None,
    ) -> Tensor:
        """Attend over ``x`` of shape ``(B, T, d_model)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(batch, time, d_model)``.
        mask : array_like of bool, optional
            True where attention is blocked. It broadcasts to ``(batch, heads, time, source)``,
            where ``source`` counts the cached tokens too.
        kv_cache : KVCache, optional
            Keys and values of the earlier tokens, extended in place.

        Returns
        -------
        Tensor
            Same shape as `x`.
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected input (B, T, {self.d_model}), not {x.shape}")
        B, T, D = x.shape
        H = self.n_heads
        qkv = self.qkv(x).reshape(B, T, 3, H, D // H)
        offset = 0 if kv_cache is None else kv_cache.length
        S = offset + T
        full: Array | None = None
        if self.causal:
            full = np.arange(S)[None, :] > (offset + np.arange(T))[:, None]
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            full = m if full is None else full | m
        if kv_cache is None:
            y = _packed_attention(qkv, full)
        else:
            q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
            k, v = kv_cache.update(k, v)
            y = F.scaled_dot_product_attention(q, k, v, full).transpose(0, 2, 1, 3)
        out: Tensor = self.proj(y.reshape(B, T, D))
        return out


def _packed_attention(qkv: Tensor, mask: Array | None) -> Tensor:
    """Attention ``(B, T, H, d_head)`` from packed ``qkv`` ``(B, T, 3, H, d_head)``, one node.

    Splitting q, k and v as separate nodes would scatter three zero-padded adjoints back
    into ``qkv``; one node writes the single packed adjoint, and keeps every batched matrix
    product on C-contiguous operands.
    """
    split = qkv.data.transpose(2, 0, 3, 1, 4)  # (3, B, H, T, d)
    heads = recycled_empty(split.shape, split.dtype)
    np.copyto(heads, split)
    out, back = F._attend(heads[0], heads[1], heads[2], mask)

    def vjp(g: Array) -> tuple[Array]:
        grads = back(np.ascontiguousarray(g.transpose(0, 2, 1, 3)), True, True, True)
        d = recycled_empty(qkv.shape, qkv.dtype)
        for i, gi in enumerate(grads):
            d[:, :, i] = np.swapaxes(gi, 1, 2)
        return (d,)

    return Tensor.from_op(out.transpose(0, 2, 1, 3), (qkv,), vjp)


class TransformerBlock(Module):
    """Pre-LN block: ``x + attn(ln1(x))``, then ``x + mlp(ln2(x))``.

    Normalizing inside the residual branch keeps the residual stream an identity path,
    which lets deep stacks train without warmup tricks (Xiong et al. 2020). With
    ``causal=False`` every position attends to every other, as in an encoder.

    Parameters
    ----------
    d_model : int
        Width of the block.
    n_heads : int
        Number of attention heads, a divisor of `d_model`.
    rng : numpy.random.Generator or int, optional
        Generator, or seed, for the initial weights. Defaults to ``DEFAULT_SEED``.
    mlp_ratio : int, default 4
        Hidden width of the MLP, in units of `d_model`.
    dropout : float, default 0.0
        Dropout probability, in ``[0, 1)``.
    causal : bool, default True
        Block attention to later tokens.

    References
    ----------
    R. Xiong et al., "On layer normalization in the Transformer architecture", *ICML*,
    2020; A. Radford et al., "Language models are unsupervised multitask learners",
    OpenAI, 2019.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.TransformerBlock(8, 2, rng=0)(nn.Tensor(np.zeros((2, 3, 8)))).shape
    (2, 3, 8)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        causal: bool = True,
    ) -> None:
        super().__init__()
        _validation.integer(mlp_ratio, "mlp_ratio", minimum=1)
        gen = as_rng(rng)
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, rng=gen, causal=causal)
        self.ln2 = LayerNorm(d_model)
        self.mlp = MLP([d_model, mlp_ratio * d_model, d_model], activation="gelu", rng=gen)
        self.drop = Dropout(dropout, rng=gen)

    def forward(
        self,
        x: Tensor,
        mask: npt.ArrayLike | None = None,
        kv_cache: KVCache | None = None,
    ) -> Tensor:
        """Apply the block to ``x`` of shape ``(B, T, d_model)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(batch, time, d_model)``.
        mask : array_like of bool, optional
            True where attention is blocked. It broadcasts to ``(batch, heads, time, source)``,
            where ``source`` counts the cached tokens too.
        kv_cache : KVCache, optional
            Keys and values of the earlier tokens, extended in place.

        Returns
        -------
        Tensor
            Same shape as `x`.
        """
        h: Tensor = self.drop(self.attn(self.ln1(x), mask, kv_cache))
        x = x + h
        out: Tensor = x + self.drop(self.mlp(self.ln2(x)))
        return out
