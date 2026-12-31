"""A small decoder with a :class:`~generativeaikit.interpretability.HookPoint` at every named
activation.

Its layers are the engine's own (:class:`~generativeaikit.neural.CausalSelfAttention`,
:class:`~generativeaikit.neural.LayerNorm`, :class:`~generativeaikit.neural.MLP`); only the
attention forward is spelled out head by head, so the pattern and each head's output can be read and
patched. With ``mlp=False, norm=False`` it is the attention-only model of Elhage et al. (2021),
whose logits are an exact sum over paths.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.interpretability.systems.hooks import HookPoint

__all__ = ["HeadAttention", "HookedBlock", "HookedTransformer", "head_weights"]

Array = np.ndarray
Rng = np.random.Generator | int


class HeadAttention(nn.Module):
    """Causal multi-head attention whose pattern and per-head outputs are hook points.

    The weights live in an engine :class:`~generativeaikit.neural.CausalSelfAttention` (``.attn``),
    so the output equals ``attn(x)`` (tested); the forward pass is written head by head.

    Hook points: ``hook_pattern`` ``(B, H, T, T)``, ``hook_z`` ``(B, T, H, d_head)`` (the
    weighted values before the output projection).

    Parameters
    ----------
    d_model : int
        Size of the residual stream, a multiple of ``n_heads``.
    n_heads : int
        Number of heads ``H``; each has ``d_head = d_model // n_heads``.
    rng : int or numpy.random.Generator, optional
        Seed or generator of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> HeadAttention(8, 2, rng=0)(nn.Tensor(np.zeros((1, 3, 8)))).shape
    (1, 3, 8)
    """

    def __init__(self, d_model: int, n_heads: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        self.attn = nn.CausalSelfAttention(d_model, n_heads, rng=rng, bias=False)
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.hook_pattern = HookPoint()
        self.hook_z = HookPoint()

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Attend over ``x``; each position sees itself and earlier ones.

        Parameters
        ----------
        x : Tensor
            ``(B, T, d_model)`` activations.

        Returns
        -------
        Tensor
            ``(B, T, d_model)`` sum of the heads' outputs.
        """
        B, T, D = x.shape
        H, d = self.n_heads, self.d_head
        qkv = self.attn.qkv(x).reshape(B, T, 3, H, d)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(d))
        hidden = np.triu(np.ones((T, T), dtype=bool), 1)
        pattern = self.hook_pattern(nn.softmax(nn.masked_fill(scores, hidden, -np.inf)))
        z = self.hook_z((pattern @ v).transpose(0, 2, 1, 3))
        out: nn.Tensor = self.attn.proj(z.reshape(B, T, D))
        return out


class HookedBlock(nn.Module):
    """A pre-LN block (optionally without norms or MLP) with residual hook points.

    Hook points: ``hook_resid_pre``, ``hook_attn_out``, ``hook_resid_mid``,
    ``hook_mlp_in``, ``hook_mlp_out``, ``hook_resid_post`` (the MLP ones only with an MLP).

    Parameters
    ----------
    d_model : int
        Size of the residual stream, a multiple of ``n_heads``.
    n_heads : int
        Number of attention heads.
    rng : int or numpy.random.Generator, optional
        Seed or generator of the initial weights.
    mlp : bool, default True
        Include the MLP sublayer.
    norm : bool, default True
        Include the layer norms.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        mlp: bool = True,
        norm: bool = True,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model) if norm else None
        self.attn = HeadAttention(d_model, n_heads, rng=rng)
        self.ln2 = nn.LayerNorm(d_model) if norm and mlp else None
        self.mlp = (
            nn.MLP([d_model, 4 * d_model, d_model], activation="gelu", rng=rng) if mlp else None
        )
        self.hook_resid_pre = HookPoint()
        self.hook_attn_out = HookPoint()
        self.hook_resid_mid = HookPoint()
        self.hook_mlp_in = HookPoint() if mlp else None
        self.hook_mlp_out = HookPoint() if mlp else None
        self.hook_resid_post = HookPoint()

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Add the attention's output, then the MLP's, to the residual stream.

        Parameters
        ----------
        x : Tensor
            ``(B, T, d_model)`` residual stream.

        Returns
        -------
        Tensor
            ``(B, T, d_model)`` updated stream.
        """
        x = self.hook_resid_pre(x)
        h = x if self.ln1 is None else self.ln1(x)
        x = self.hook_resid_mid(x + self.hook_attn_out(self.attn(h)))
        if self.mlp is not None and self.hook_mlp_in is not None and self.hook_mlp_out is not None:
            m = self.hook_mlp_in(x if self.ln2 is None else self.ln2(x))
            x = x + self.hook_mlp_out(self.mlp(m))
        out: nn.Tensor = self.hook_resid_post(x)
        return out


class HookedTransformer(nn.Module):
    """A decoder with learned positions, an untied unembedding and hook points.

    Parameters
    ----------
    vocab : int
        Number of distinct tokens.
    d_model : int
        Size of the residual stream, a multiple of ``n_heads``.
    n_layers : int
        Number of blocks ``L``.
    n_heads : int
        Attention heads per block ``H``.
    context : int
        Longest sequence the learned positions cover.
    seed : int, default 2026
        Seed of the initial weights.
    mlp, norm : bool, default True
        Include the MLP sublayers and the layer norms (``False, False`` gives the attention-only
        model of Elhage et al. 2021).
    n_out : int, optional
        Output classes; ``vocab`` by default.

    Notes
    -----
    Hook points: ``hook_embed``, ``hook_pos``, every block's, and ``hook_resid_final``
    (after ``ln_f``, before the unembedding).

    References
    ----------
    N. Elhage et al., "A mathematical framework for Transformer circuits", Transformer
    Circuits Thread, 2021; N. Nanda and J. Bloom, "TransformerLens", 2022.

    Examples
    --------
    >>> import numpy as np
    >>> m = HookedTransformer(5, 8, 2, 2, 4, seed=0, mlp=False, norm=False)
    >>> m(np.zeros((1, 4), dtype=int)).shape
    (1, 4, 5)
    """

    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        context: int,
        seed: int = DEFAULT_SEED,
        mlp: bool = True,
        norm: bool = True,
        n_out: int | None = None,
    ) -> None:
        super().__init__()
        for value, name in [(vocab, "vocab"), (d_model, "d_model"), (n_layers, "n_layers")]:
            _validation.integer(value, name, minimum=1)
        _validation.integer(context, "context", minimum=1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.vocab, self.d_model, self.context = vocab, d_model, context
        self.n_layers, self.n_heads = n_layers, n_heads
        self.mlp, self.norm, self.n_out = mlp, norm, n_out or vocab
        self.tok = nn.Embedding(vocab, d_model, rng=rng, std=0.1)
        self.pos = nn.Embedding(context, d_model, rng=rng, std=0.1)
        self.blocks = [
            HookedBlock(d_model, n_heads, rng=rng, mlp=mlp, norm=norm) for _ in range(n_layers)
        ]
        self.ln_f = nn.LayerNorm(d_model) if norm else None
        self.unembed = nn.Linear(d_model, self.n_out, bias=False, rng=rng)
        self.hook_embed = HookPoint()
        self.hook_pos = HookPoint()
        self.hook_resid_final = HookPoint()

    def residual(self, ids: Array) -> nn.Tensor:
        """The residual stream after the last block, before ``ln_f``.

        Parameters
        ----------
        ids : numpy.ndarray of int
            ``(B, T)`` tokens.

        Returns
        -------
        Tensor
            ``(B, T, d_model)`` activations.

        Raises
        ------
        ValueError
            If ``T`` exceeds ``context``.
        """
        _validation.array(ids, "ids", ndim=2, kind="iu")
        T = ids.shape[1]
        if self.context < T:
            raise ValueError(f"{T} positions exceed the context {self.context}")
        x = self.hook_embed(self.tok(ids)) + self.hook_pos(self.pos(np.arange(T)))
        for block in self.blocks:
            x = block(x)
        out: nn.Tensor = x
        return out

    def unembed_residual(self, x: nn.Tensor) -> nn.Tensor:
        """``ln_f`` then the unembedding: the logit lens of any residual ``x``.

        Parameters
        ----------
        x : Tensor
            ``(..., d_model)`` residual stream of any layer.

        Returns
        -------
        Tensor
            ``(..., n_out)`` logits.
        """
        h = self.hook_resid_final(x if self.ln_f is None else self.ln_f(x))
        out: nn.Tensor = self.unembed(h)
        return out

    def forward(self, ids: Array) -> nn.Tensor:
        """The logits of the next token (or class) at every position.

        Parameters
        ----------
        ids : numpy.ndarray of int
            ``(B, T)`` tokens.

        Returns
        -------
        Tensor
            ``(B, T, n_out)`` logits.

        Raises
        ------
        ValueError
            If ``T`` exceeds ``context``.
        """
        return self.unembed_residual(self.residual(ids))


def head_weights(attention: HeadAttention) -> tuple[Array, Array, Array, Array]:
    """The weight matrices of each head, as copies.

    Parameters
    ----------
    attention : HeadAttention
        The attention layer to split.

    Returns
    -------
    W_Q, W_K, W_V : numpy.ndarray
        ``(H, d_model, d_head)`` query, key and value matrices.
    W_O : numpy.ndarray
        ``(H, d_head, d_model)`` output matrices.

    Examples
    --------
    >>> [w.shape for w in head_weights(HeadAttention(8, 2, rng=0))]
    [(2, 8, 4), (2, 8, 4), (2, 8, 4), (2, 4, 8)]
    """
    W = attention.attn.qkv.weight.data
    D = W.shape[0]
    H, d = attention.n_heads, attention.d_head
    Wq, Wk, Wv = (W[:, i * D : (i + 1) * D].reshape(D, H, d).transpose(1, 0, 2) for i in range(3))
    Wo = attention.attn.proj.weight.data.reshape(H, d, D)
    return Wq.copy(), Wk.copy(), Wv.copy(), Wo.copy()
