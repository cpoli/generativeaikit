"""Smaller key-value caches: multi-query, grouped-query and multi-head latent attention.

At decode time a transformer re-reads every cached key and value, so the cache size per
token (``2 * heads * head_dim`` numbers per layer for multi-head attention) sets memory
traffic. Sharing key-value heads (MQA, GQA) or caching one low-rank latent (MLA) cuts it.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.systems.self_attention import SelfAttention
from generativeaikit.attention.utils.heads import Rng, split_heads
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "GroupedQueryAttention",
    "LatentCache",
    "MultiHeadLatentAttention",
    "MultiQueryAttention",
    "cache_bytes",
    "mha_to_gqa",
]


class GroupedQueryAttention(SelfAttention):
    """Self-attention in which groups of query heads share one key-value head.

    ``n_kv_heads = n_heads`` is multi-head attention and ``n_kv_heads = 1`` is
    multi-query attention; the cache holds ``n_kv_heads`` heads, expanded to every query
    head only after the cache update.

    Parameters
    ----------
    d_model, n_heads, rng, bias, causal
        As for :class:`~generativeaikit.attention.SelfAttention`.
    n_kv_heads : int, optional
        Key-value heads, dividing ``n_heads``; by default ``n_heads``.

    Raises
    ------
    ValueError
        ``n_kv_heads`` does not divide ``n_heads``.

    References
    ----------
    J. Ainslie et al., "GQA: training generalized multi-query transformer models from
    multi-head checkpoints", *EMNLP*, 2023.

    Examples
    --------
    >>> attn = GroupedQueryAttention(8, 4, rng=0, n_kv_heads=2)
    >>> cache = attn.new_cache()
    >>> _ = attn(nn.Tensor(np.zeros((1, 3, 8))), kv_cache=cache)
    >>> cache.k.shape
    (1, 2, 3, 2)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
        *,
        n_kv_heads: int | None = None,
    ) -> None:
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        super().__init__(d_model, n_heads, rng, bias, causal)

    def _init_projections(self, bias: bool) -> None:
        G = self.n_kv_heads
        _validation.integer(G, "n_kv_heads", minimum=1)
        if self.n_heads % G:
            raise ValueError(f"n_kv_heads {G} does not divide n_heads {self.n_heads}")
        self.q = nn.Linear(self.d_model, self.d_model, bias=bias, rng=self.gen)
        self.kv = nn.Linear(self.d_model, 2 * G * self.head_dim, bias=bias, rng=self.gen)

    def _expand(self, t: nn.Tensor) -> nn.Tensor:
        index = np.arange(self.n_heads) // (self.n_heads // self.n_kv_heads)
        return t[:, index]

    def project(
        self, x: nn.Tensor, kv_cache: nn.KVCache | None
    ) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        """Queries of every head; keys and values of the shared heads, expanded.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` inputs, the new tokens only when there is a cache.
        kv_cache : generativeaikit.neural.KVCache or None
            The cache of the earlier tokens, extended in place.

        Returns
        -------
        q : generativeaikit.neural.Tensor
            ``(B, H, T, d)``, the queries of the new tokens.
        k : generativeaikit.neural.Tensor
            ``(B, H, S, d)``, all keys so far, each shared head repeated for its group.
        v : generativeaikit.neural.Tensor
            ``(B, H, S, d)``, the values that go with them.
        """
        q = split_heads(self.q(x), self.n_heads)
        kv = self.kv(x)
        n = self.n_kv_heads * self.head_dim
        k, v = split_heads(kv[..., :n], self.n_kv_heads), split_heads(kv[..., n:], self.n_kv_heads)
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)
        return q, self._expand(k), self._expand(v)


class MultiQueryAttention(GroupedQueryAttention):
    """Self-attention with one key-value head shared by every query head.

    Parameters
    ----------
    d_model, n_heads, rng, bias, causal
        As for :class:`~generativeaikit.attention.SelfAttention`.

    References
    ----------
    N. Shazeer, "Fast transformer decoding: one write-head is all you need",
    arXiv:1911.02150, 2019.

    Examples
    --------
    >>> MultiQueryAttention(8, 4, rng=0).kv.weight.shape
    (8, 4)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
    ) -> None:
        super().__init__(d_model, n_heads, rng, bias, causal, n_kv_heads=1)


def mha_to_gqa(attn: nn.Module, n_kv_heads: int) -> GroupedQueryAttention:
    """Convert multi-head attention to grouped-query attention by mean-pooling key-value heads.

    The query and output projections are copied; each group's key and value
    projections are the mean of its heads' (Ainslie et al.'s checkpoint conversion,
    followed in the paper by a short "uptraining").

    Parameters
    ----------
    attn : generativeaikit.neural.CausalSelfAttention or generativeaikit.attention.SelfAttention
        A layer with a packed ``qkv`` projection, left unchanged.
    n_kv_heads : int
        Key-value heads of the new layer, dividing ``attn.n_heads``.

    Returns
    -------
    generativeaikit.attention.GroupedQueryAttention
        A new layer with copied weights.

    Raises
    ------
    TypeError
        ``attn`` has no packed projection.

    Examples
    --------
    >>> mha = nn.CausalSelfAttention(8, 4, rng=0)
    >>> x = nn.Tensor(np.random.default_rng(0).normal(size=(1, 5, 8)))
    >>> np.allclose(mha_to_gqa(mha, 4)(x).data, mha(x).data)
    True
    """
    if not isinstance(attn, nn.CausalSelfAttention | SelfAttention) or not hasattr(attn, "qkv"):
        raise TypeError(f"expected a packed multi-head layer, not {type(attn).__name__}")
    D, H = attn.d_model, attn.n_heads
    has_bias = attn.qkv.bias is not None
    out = GroupedQueryAttention(D, H, bias=has_bias, causal=attn.causal, n_kv_heads=n_kv_heads)
    dh, G = D // H, out.n_kv_heads

    def pool(a: np.ndarray) -> np.ndarray:  # (..., H * dh) -> (..., G * dh)
        lead = a.shape[:-1]
        out: np.ndarray = a.reshape(*lead, G, H // G, dh).mean(axis=-2).reshape(*lead, G * dh)
        return out

    params = [("weight", attn.qkv.weight), ("bias", attn.qkv.bias)]
    for name, t in params:
        if t is None:
            continue
        w = t.data
        getattr(out.q, name).data[...] = w[..., :D]
        getattr(out.kv, name).data[...] = np.concatenate(
            [pool(w[..., D : 2 * D]), pool(w[..., 2 * D :])], axis=-1
        )
    out.proj.load_state_dict(attn.proj.state_dict())
    return out


class LatentCache(nn.KVCache):
    """A cache of the low-rank latents of :class:`MultiHeadLatentAttention`.

    The latent is stored in ``k`` as ``(B, 1, length, d_latent)`` so that
    ``length`` works unchanged; ``v`` stays ``None``.

    Examples
    --------
    >>> cache = LatentCache()
    >>> cache.update_latent(nn.Tensor(np.zeros((2, 3, 4)))).shape, cache.length
    ((2, 3, 4), 3)
    """

    def update(self, k: nn.Tensor, v: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Not supported: a latent cache stores latents, see :meth:`update_latent`.

        Parameters
        ----------
        k, v : generativeaikit.neural.Tensor
            Ignored.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("a LatentCache stores latents; call update_latent")

    def update_latent(self, c: nn.Tensor) -> nn.Tensor:
        """Append the latents of new tokens and return all of them.

        Parameters
        ----------
        c : generativeaikit.neural.Tensor
            ``(B, T, d_latent)``, the latents of the new tokens.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, S, d_latent)``, the latents of every token so far.
        """
        B, T, d = c.shape
        new = c.reshape(B, 1, T, d)
        self.k = new if self.k is None else nn.concat([self.k, new], axis=-2)
        return self.k.reshape(B, self.k.shape[-2], d)


class MultiHeadLatentAttention(SelfAttention):
    """Self-attention whose keys and values are up-projected from one cached latent per token.

    ``c = x W_down`` (``d_latent`` numbers) is all that is cached; per-head keys and
    values are ``c W_up``. This version omits DeepSeek-V2's decoupled rotary key, so it
    is used with absolute positions.

    Parameters
    ----------
    d_model, n_heads, rng, bias, causal
        As for :class:`~generativeaikit.attention.SelfAttention`.
    d_latent : int
        The latent width, the numbers cached per token (default 8).

    References
    ----------
    DeepSeek-AI, "DeepSeek-V2: a strong, economical, and efficient mixture-of-experts
    language model", arXiv:2405.04434, 2024, sec. 2.1.

    Examples
    --------
    >>> attn = MultiHeadLatentAttention(8, 2, rng=0, d_latent=3)
    >>> cache = attn.new_cache()
    >>> _ = attn(nn.Tensor(np.zeros((1, 4, 8))), kv_cache=cache)
    >>> cache_bytes([cache]) == 4 * 3 * 8
    True
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        bias: bool = True,
        causal: bool = True,
        *,
        d_latent: int = 8,
    ) -> None:
        self.d_latent = d_latent
        super().__init__(d_model, n_heads, rng, bias, causal)

    def _init_projections(self, bias: bool) -> None:
        _validation.integer(self.d_latent, "d_latent", minimum=1)
        D = self.d_model
        self.q = nn.Linear(D, D, bias=bias, rng=self.gen)
        self.kv_down = nn.Linear(D, self.d_latent, bias=bias, rng=self.gen)
        self.kv_up = nn.Linear(self.d_latent, 2 * D, bias=bias, rng=self.gen)

    def new_cache(self) -> LatentCache:
        """Create an empty cache, which stores latents rather than keys and values.

        Returns
        -------
        generativeaikit.attention.LatentCache
            The cache to pass as ``kv_cache``.
        """
        return LatentCache()

    def project(
        self, x: nn.Tensor, kv_cache: nn.KVCache | None
    ) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        """Queries, and keys and values up-projected from all latents so far.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` inputs, the new tokens only when there is a cache.
        kv_cache : generativeaikit.attention.LatentCache or None
            The cache of the earlier tokens, extended in place.

        Returns
        -------
        q : generativeaikit.neural.Tensor
            ``(B, H, T, d)``, the queries of the new tokens.
        k : generativeaikit.neural.Tensor
            ``(B, H, S, d)``, the keys up-projected from every latent.
        v : generativeaikit.neural.Tensor
            ``(B, H, S, d)``, the values that go with them.

        Raises
        ------
        TypeError
            ``kv_cache`` is not a :class:`LatentCache`.
        """
        c = self.kv_down(x)
        if kv_cache is not None:
            if not isinstance(kv_cache, LatentCache):
                raise TypeError("MultiHeadLatentAttention needs a LatentCache (new_cache())")
            c = kv_cache.update_latent(c)
        kv = self.kv_up(c)
        D = self.d_model
        q = split_heads(self.q(x), self.n_heads)
        return q, split_heads(kv[..., :D], self.n_heads), split_heads(kv[..., D:], self.n_heads)


def cache_bytes(caches: Iterable[nn.KVCache]) -> int:
    """The bytes held by the keys, values or latents of some caches.

    Parameters
    ----------
    caches : iterable of generativeaikit.neural.KVCache
        For instance one cache per layer, as from :meth:`TransformerLM.new_cache
        <generativeaikit.attention.TransformerLM.new_cache>`.

    Returns
    -------
    int
        The total size; empty caches count 0.

    Examples
    --------
    >>> cache = nn.KVCache()
    >>> _ = cache.update(nn.Tensor(np.zeros((1, 2, 3, 4))), nn.Tensor(np.zeros((1, 2, 3, 4))))
    >>> cache_bytes([cache])
    384
    """
    return sum(t.data.nbytes for c in caches for t in (c.k, c.v) if t is not None)
