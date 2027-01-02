"""Permutation language modelling with two-stream attention (XLNet)."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import BoolArray, IntArray

__all__ = ["PermutationLM", "permutation_loss", "permutation_masks"]


def permutation_masks(order: IntArray) -> tuple[BoolArray, BoolArray]:
    """Attention masks of the content and query streams for one factorization order.

    Parameters
    ----------
    order
        ``(T,)`` permutation: ``order[i]`` is the position predicted ``i``-th.

    Returns
    -------
    tuple of numpy.ndarray
        Two ``(T, T)`` arrays, ``True`` where row ``t`` may not see column ``s``. The
        content stream sees itself and everything earlier in the order; the query stream
        sees only what is strictly earlier, so it never sees the token it predicts.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.permutation import permutation_masks
    >>> content, query = permutation_masks(np.array([2, 0, 1]))
    >>> (~query).astype(int).tolist()
    [[0, 0, 1], [1, 0, 1], [0, 0, 0]]
    """
    _validation.array(order, "order", ndim=1, kind="iu")
    T = len(order)
    if not np.array_equal(np.sort(order), np.arange(T)):
        raise ValueError("order must be a permutation of 0 .. T - 1")
    rank = np.argsort(order)
    return rank[None, :] > rank[:, None], rank[None, :] >= rank[:, None]


class PermutationLM(nn.Module):
    """A Transformer that can predict its tokens in any order.

    Every position has two hidden states. The content state :math:`h_t` encodes the token
    and its context. The query state :math:`g_t` starts from one shared vector and knows
    the position but not the token; it is the one that predicts. Both use the same weights:

    .. math::

       g_t &\\leftarrow \\mathrm{Attn}(Q = g_t,\\ KV = h_{<t}), \\\\
       h_t &\\leftarrow \\mathrm{Attn}(Q = h_t,\\ KV = h_{\\le t}),

    where :math:`<t` means the tokens earlier in the order, and :math:`\\le t` those and
    the token itself.

    A learned start vector, visible to all, gives the first prediction something to attend
    to. Learned absolute positions replace XLNet's relative ones, and there is no
    Transformer-XL memory.

    Parameters
    ----------
    vocab : int
        Vocabulary size.
    d_model : int
        Width, a multiple of ``n_heads``.
    n_layers : int
        Number of Transformer blocks.
    n_heads : int
        Attention heads per block.
    context : int
        Longest input, in tokens.
    seed : int
        Seed of the initial weights.

    References
    ----------
    Z. Yang et al., "XLNet: generalized autoregressive pretraining for language
    understanding", *NeurIPS*, 2019, sec. 2.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.permutation import PermutationLM
    >>> m = PermutationLM(5, 8, 1, 2, 4, seed=0)
    >>> m(np.zeros((2, 4), dtype=int), np.array([3, 1, 0, 2])).shape
    (2, 4, 5)
    """

    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        context: int,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        for value, name in [(vocab, "vocab"), (n_layers, "n_layers"), (context, "context")]:
            _validation.integer(value, name, minimum=1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.vocab, self.context = vocab, context
        self.tok = nn.Embedding(vocab, d_model, rng=rng)
        self.pos = nn.Embedding(context, d_model, rng=rng)
        self.special = nn.Embedding(2, d_model, rng=rng)  # 0: start vector, 1: query
        self.blocks = [
            nn.TransformerBlock(d_model, n_heads, rng=rng, causal=False) for _ in range(n_layers)
        ]
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False, rng=rng)

    def forward(
        self, ids: IntArray, order: IntArray, blocked: BoolArray | None = None
    ) -> nn.Tensor:
        """Logits ``(B, T, vocab)`` of each token given those earlier in ``order``.

        Parameters
        ----------
        ids
            ``(B, T)`` token ids, with ``T`` at most ``context``.
        order
            ``(T,)`` factorization order, shared by the batch.
        blocked
            ``(T, T)`` further pairs to hide, ``True`` where row ``t`` may not see
            column ``s``. A content state always sees itself.

        Returns
        -------
        generativeaikit.neural.Tensor
            Logits at every position, from the query stream.
        """
        _validation.array(ids, "ids", ndim=2, kind="iu")
        B, T = ids.shape
        if self.context < T:
            raise ValueError(f"{T} positions exceed the context {self.context}")
        if len(order) != T:
            raise ValueError(f"the order has {len(order)} entries for {T} tokens")
        content, query = permutation_masks(order)
        if blocked is not None:
            _validation.array(blocked, "blocked", shape=(T, T), kind="b")
            content = content | (blocked & ~np.eye(T, dtype=bool))
            query = query | blocked
        # Column 0 is the start vector: visible to all, and itself seeing nothing else.
        hide = np.ones((T + 1, T + 1), dtype=bool)
        hide[:, 0] = False
        hide[1:, 1:] = content
        see = np.concatenate([np.zeros((T, 1), dtype=bool), query], axis=1)

        place = self.pos(np.arange(T))
        start = self.special(np.zeros((B, 1), dtype=np.int64))
        h = nn.concat([start, self.tok(ids) + place], axis=1)
        g = self.special(np.ones((B, T), dtype=np.int64)) + place
        for block in self.blocks:
            g = _query_step(block, g, h, see)
            h = block(h, hide)
        out: nn.Tensor = self.head(self.ln_f(g))
        return out


def _query_step(
    block: nn.TransformerBlock, g: nn.Tensor, h: nn.Tensor, mask: BoolArray
) -> nn.Tensor:
    """One block on the query stream: queries from ``g``, keys and values from ``h``."""
    attn = block.attn
    B, T, D = g.shape
    H = attn.n_heads

    def split(x: nn.Tensor) -> nn.Tensor:
        packed: nn.Tensor = attn.qkv(block.ln1(x))
        return packed.reshape(B, x.shape[1], 3, H, D // H)

    q = split(g)[:, :, 0].transpose(0, 2, 1, 3)
    keys = split(h)
    k, v = (keys[:, :, i].transpose(0, 2, 1, 3) for i in (1, 2))
    y = nn.scaled_dot_product_attention(q, k, v, mask).transpose(0, 2, 1, 3)
    g = g + attn.proj(y.reshape(B, T, D))
    out: nn.Tensor = g + block.mlp(block.ln2(g))
    return out


def permutation_loss(model: PermutationLM, ids: IntArray, order: IntArray) -> nn.Tensor:
    """Mean negative log-likelihood of ``ids`` factorized in the given order.

    .. math::

       -\\frac1T \\sum_{i=1}^{T} \\log p(x_{z_i} \\mid x_{z_1}, \\dots, x_{z_{i-1}}).

    Averaged over random orders :math:`z` it is XLNet's objective; with the identity order
    it is an ordinary left-to-right language model.

    Parameters
    ----------
    model
        The two-stream model.
    ids
        ``(B, T)`` token ids.
    order
        ``(T,)`` factorization order.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss in nats per token.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems import permutation
    >>> m = permutation.PermutationLM(5, 8, 1, 2, 4, seed=0)
    >>> loss = permutation.permutation_loss(m, np.zeros((2, 4), dtype=int), np.arange(4))
    >>> loss.shape
    ()
    """
    logits = model(ids, order)
    return nn.cross_entropy(logits.reshape(-1, model.vocab), ids.reshape(-1))
