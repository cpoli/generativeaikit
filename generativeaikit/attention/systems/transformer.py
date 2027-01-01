"""A configurable decoder-only transformer and the measurements the examples share.

:class:`TransformerLM` is a TinyGPT-shaped stack whose attention layer, position scheme,
normalization, MLP and norm placement are all switchable, so one example can swap a
single component and keep the rest fixed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.core.base import PositionLoss, SaturationResult
from generativeaikit.attention.systems.self_attention import attention_probs
from generativeaikit.attention.utils.heads import Array, Rng, as_generator
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "Block",
    "GatedMLP",
    "TransformerLM",
    "layer_grad_norms",
    "loss_by_position",
    "softmax_saturation",
    "task_accuracy",
    "task_loss",
    "task_targets",
]

AttentionFactory = Callable[..., nn.Module]
GATES: dict[str, Callable[[nn.Tensor], nn.Tensor]] = {
    "sigmoid": nn.sigmoid,
    "gelu": nn.gelu,
    "silu": nn.silu,
    "relu": nn.relu,
    "linear": lambda x: x,
}
MLPS = {"gelu": None, "relu": None, "glu": "sigmoid", "geglu": "gelu", "swiglu": "silu"}
MLPS |= {"reglu": "relu", "bilinear": "linear"}
NORMS: dict[str, Callable[[int], nn.Module]] = {"layer": nn.LayerNorm, "rms": nn.RMSNorm}
RESIDUAL = ("attn.proj.weight", "mlp.layers.1.weight", "mlp.down.weight")


def softmax_saturation(
    dims: Sequence[int], n_keys: int = 64, n_samples: int = 256, seed: int = 0, scaled: bool = True
) -> SaturationResult:
    """How the softmax of random dot products sharpens with the key dimension.

    With unit-normal queries and keys, ``q . k`` has variance ``d``; dividing by
    ``sqrt(d)`` brings it back to 1. Unscaled, the softmax tends to one-hot and its
    Jacobian ``diag(p) - p p^T`` (the gradient path) vanishes.

    Parameters
    ----------
    dims : sequence of int
        The key dimensions ``d`` to try.
    n_keys : int
        Keys per query (default 64).
    n_samples : int
        Queries per dimension (default 256).
    seed : int
        The seed of the random vectors.
    scaled : bool
        Divide the logits by ``sqrt(d)`` (default ``True``).

    Returns
    -------
    generativeaikit.attention.SaturationResult
        The logit spread, entropy and Jacobian norm at each dimension.

    References
    ----------
    A. Vaswani et al., "Attention is all you need", *NeurIPS*, 2017, sec. 3.2.1, fn. 4.

    Examples
    --------
    >>> r = softmax_saturation([4, 256], scaled=False)
    >>> bool(r.logit_std[1] > 10 * r.logit_std[0] / 2), bool(r.entropy[1] < r.entropy[0])
    (True, True)
    """
    _validation.integer(n_keys, "n_keys", minimum=2)
    _validation.integer(n_samples, "n_samples", minimum=1)
    rng = np.random.default_rng(seed)
    d_arr = np.asarray(dims, dtype=np.int64)
    std, ent, jac = (np.empty(len(d_arr)) for _ in range(3))
    for i, d in enumerate(d_arr):
        _validation.integer(int(d), "dim", minimum=1)
        q = rng.normal(size=(n_samples, 1, d))
        k = rng.normal(size=(n_samples, n_keys, d))
        s = (q * k).sum(-1) / (np.sqrt(d) if scaled else 1.0)
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        J = p[:, :, None] * np.eye(n_keys) - p[:, :, None] * p[:, None, :]
        std[i] = s.std()
        ent[i] = float(-(p * np.log(np.maximum(p, 1e-300))).sum(-1).mean())
        jac[i] = float(np.sqrt((J**2).sum((1, 2))).mean())
    return SaturationResult(d_arr, std, ent, jac, scaled)


class GatedMLP(nn.Module):
    """The gated feed-forward layer ``W_down (act(x W_gate) * x W_up)``, without biases.

    ``activation`` picks the variant: ``"sigmoid"`` (GLU), ``"gelu"`` (GEGLU),
    ``"silu"`` (SwiGLU), ``"relu"`` (ReGLU) or ``"linear"`` (bilinear).

    Parameters
    ----------
    d_model : int
        The input and output size.
    hidden : int
        The size of the gate and of the gated layer.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.
    activation : {"sigmoid", "gelu", "silu", "relu", "linear"}
        The function applied to the gate (default ``"silu"``).

    Raises
    ------
    ValueError
        ``activation`` is unknown.

    References
    ----------
    N. Shazeer, "GLU variants improve transformer", arXiv:2002.05202, 2020.

    Examples
    --------
    >>> GatedMLP(4, 6, rng=0).num_parameters()
    72
    """

    def __init__(
        self, d_model: int, hidden: int, rng: Rng = DEFAULT_SEED, activation: str = "silu"
    ) -> None:
        super().__init__()
        if activation not in GATES:
            raise ValueError(f"activation must be one of {sorted(GATES)}, not {activation!r}")
        gen = as_generator(rng)
        self.activation = activation
        self.gate = nn.Linear(d_model, hidden, bias=False, rng=gen)
        self.up = nn.Linear(d_model, hidden, bias=False, rng=gen)
        self.down = nn.Linear(hidden, d_model, bias=False, rng=gen)

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Apply the layer.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(..., d_model)`` inputs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(..., d_model)``.
        """
        out: nn.Tensor = self.down(GATES[self.activation](self.gate(x)) * self.up(x))
        return out


class Block(nn.Module):
    """One transformer block with a switchable attention, norm, MLP and norm placement.

    Parameters
    ----------
    d_model : int
        The model width; must be divisible by ``n_heads``.
    n_heads : int
        The number of attention heads.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.
    attention : callable, optional
        ``attention(d_model, n_heads, rng=...)`` builds the attention layer, for instance
        ``functools.partial(ALiBiAttention)``; by default
        :class:`~generativeaikit.neural.CausalSelfAttention`.
    norm : {"layer", "rms"}
        :class:`~generativeaikit.neural.LayerNorm` (default) or
        :class:`~generativeaikit.neural.RMSNorm`.
    mlp : {"gelu", "relu", "glu", "geglu", "swiglu", "reglu", "bilinear"}
        A plain MLP with that activation (default ``"gelu"``) or, from ``"glu"`` on, a
        :class:`GatedMLP`.
    mlp_hidden : int, optional
        The MLP width; by default ``4 d`` or, for gated kinds, ``round(8 d / 3)`` (equal
        parameters).
    placement : {"pre", "post"}
        Normalize the input of each sub-layer (pre-LN, the default) or the
        residual sum (post-LN).

    Raises
    ------
    ValueError
        ``norm``, ``mlp`` or ``placement`` is unknown.

    References
    ----------
    R. Xiong et al., "On layer normalization in the transformer architecture", *ICML*,
    2020.

    Examples
    --------
    >>> blk = Block(8, 2, rng=0, norm="rms", mlp="swiglu")
    >>> blk(nn.Tensor(np.zeros((1, 3, 8)))).shape
    (1, 3, 8)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: Rng = DEFAULT_SEED,
        *,
        attention: AttentionFactory | None = None,
        norm: str = "layer",
        mlp: str = "gelu",
        mlp_hidden: int | None = None,
        placement: str = "pre",
    ) -> None:
        super().__init__()
        if norm not in NORMS:
            raise ValueError(f"norm must be one of {sorted(NORMS)}, not {norm!r}")
        if mlp not in MLPS:
            raise ValueError(f"mlp must be one of {sorted(MLPS)}, not {mlp!r}")
        if placement not in ("pre", "post"):
            raise ValueError(f'placement must be "pre" or "post", not {placement!r}')
        gen = as_generator(rng)
        gate = MLPS[mlp]
        if mlp_hidden is None:
            mlp_hidden = 4 * d_model if gate is None else round(8 * d_model / 3)
        _validation.integer(mlp_hidden, "mlp_hidden", minimum=1)
        self.placement = placement
        self.ln1 = NORMS[norm](d_model)
        factory: AttentionFactory = nn.CausalSelfAttention if attention is None else attention
        self.attn = factory(d_model, n_heads, rng=gen)
        self.ln2 = NORMS[norm](d_model)
        self.mlp: nn.Module = (
            nn.MLP([d_model, mlp_hidden, d_model], activation=mlp, rng=gen)
            if gate is None
            else GatedMLP(d_model, mlp_hidden, rng=gen, activation=gate)
        )

    def forward(
        self,
        x: nn.Tensor,
        mask: npt.ArrayLike | None = None,
        kv_cache: nn.KVCache | None = None,
    ) -> nn.Tensor:
        """Apply the block.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` inputs, the new tokens only when there is a cache.
        mask : array_like of bool, optional
            Broadcasts to ``(B, H, T, S)``; ``True`` blocks a pair, on top of the causal mask.
        kv_cache : generativeaikit.neural.KVCache, optional
            The attention layer's cache of the earlier tokens, extended in place.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, d_model)``.
        """
        if self.placement == "pre":
            x = x + self.attn(self.ln1(x), mask, kv_cache)
            out: nn.Tensor = x + self.mlp(self.ln2(x))
            return out
        x = self.ln1(x + self.attn(x, mask, kv_cache))
        post: nn.Tensor = self.ln2(x + self.mlp(x))
        return post

    def attention_input(self, x: nn.Tensor) -> nn.Tensor:
        """What the attention layer sees: ``ln1(x)`` (pre-LN) or ``x`` (post-LN).

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)``, the input of the block.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, d_model)``, the input of the attention layer.
        """
        out: nn.Tensor = self.ln1(x) if self.placement == "pre" else x
        return out


class TransformerLM(nn.Module):
    """A decoder-only language model with switchable components and a tied output head.

    Initialization follows :class:`~generativeaikit.neural.TinyGPT`: weights ``N(0, 0.02^2)`` and
    residual projections scaled by ``1 / sqrt(2 n_layers)``.

    Parameters
    ----------
    vocab : int
        The number of tokens.
    d_model : int
        The model width; must be divisible by ``n_heads``.
    n_layers : int
        The number of blocks.
    n_heads : int
        The number of attention heads.
    context : int
        The longest input with learned positions; the other schemes ignore it.
    seed : int
        The seed of the initial weights.
    attention : callable, optional
        Attention factory, as for :class:`Block`.
    positions : {"learned", "sinusoidal", "none"}
        Absolute positions added to the embeddings (default ``"learned"``); ``"none"``
        for RoPE, ALiBi or relative attention. Sinusoids are scaled by
        ``1 / sqrt(d_model)``, the inverse of Vaswani et al.'s ``sqrt(d_model)`` embedding
        scale, so that they do not swamp token embeddings of standard deviation 0.02.
    norm, mlp, mlp_hidden, placement
        As for :class:`Block`; post-LN models have no final norm.

    Raises
    ------
    ValueError
        ``positions`` is unknown.

    Examples
    --------
    >>> from generativeaikit.attention import ALiBiAttention
    >>> lm = TransformerLM(10, 8, 1, 2, context=4, attention=ALiBiAttention, positions="none")
    >>> lm(np.zeros((1, 9), dtype=int)).shape
    (1, 9, 10)
    """

    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        context: int,
        seed: int = DEFAULT_SEED,
        *,
        attention: AttentionFactory | None = None,
        positions: str = "learned",
        norm: str = "layer",
        mlp: str = "gelu",
        mlp_hidden: int | None = None,
        placement: str = "pre",
    ) -> None:
        super().__init__()
        for value, name in [(vocab, "vocab"), (n_layers, "n_layers"), (context, "context")]:
            _validation.integer(value, name, minimum=1)
        if positions not in ("learned", "sinusoidal", "none"):
            raise ValueError('positions must be "learned", "sinusoidal" or "none"')
        rng = as_generator(seed)
        self.vocab, self.d_model, self.context = vocab, d_model, context
        self.positions = positions
        self.tok = nn.Embedding(vocab, d_model, rng=rng)
        self.pos = nn.Embedding(context, d_model, rng=rng) if positions == "learned" else None
        kw = {"norm": norm, "mlp": mlp, "mlp_hidden": mlp_hidden, "placement": placement}
        self.blocks = [
            Block(d_model, n_heads, rng, attention=attention, **kw)  # type: ignore[arg-type]
            for _ in range(n_layers)
        ]
        self.ln_f = NORMS[norm](d_model) if placement == "pre" else None
        for name, t in self.named_parameters():
            if name.endswith("weight") and t.ndim == 2:
                std = 0.02 / np.sqrt(2 * n_layers) if name.endswith(RESIDUAL) else 0.02
                t.data[...] = nn.init_normal(t.shape, rng, std)

    def non_embedding_parameters(self) -> int:
        """Count the parameters outside the token and position embeddings.

        Returns
        -------
        int
            The number of scalars, for comparing models at equal size.
        """
        return sum(t.size for n, t in self.named_parameters() if not n.startswith(("tok.", "pos.")))

    def new_cache(self) -> list[nn.KVCache]:
        """One empty cache per block, of the kind its attention layer stores.

        Returns
        -------
        list of generativeaikit.neural.KVCache
            The caches to pass as ``kv_cache``.
        """
        return [getattr(b.attn, "new_cache", nn.KVCache)() for b in self.blocks]

    def embed(self, ids: npt.ArrayLike, offset: int = 0) -> nn.Tensor:
        """The token embeddings plus any absolute-position embeddings.

        Parameters
        ----------
        ids : array_like of int
            ``(B, T)`` tokens.
        offset : int
            The position of the first token (default 0).

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, d_model)``.

        Raises
        ------
        ValueError
            Learned positions past ``context``.
        """
        ids = np.asarray(ids)
        _validation.array(ids, "ids", ndim=2, kind="iu")
        T = ids.shape[1]
        x: nn.Tensor = self.tok(ids)
        if self.positions == "none":
            return x
        if self.pos is not None:
            if offset + T > self.context:
                raise ValueError(f"{offset + T} positions exceed the context {self.context}")
            out: nn.Tensor = x + self.pos(np.arange(offset, offset + T))
            return out
        table = nn.sinusoidal_positions(offset + T, self.d_model)[offset:] / np.sqrt(self.d_model)
        embedded: nn.Tensor = x + table
        return embedded

    def _head(self, x: nn.Tensor) -> nn.Tensor:
        if self.ln_f is not None:
            x = self.ln_f(x)
        out: nn.Tensor = nn.linear(x, self.tok.weight.transpose())
        return out

    def forward(
        self,
        ids: npt.ArrayLike,
        mask: npt.ArrayLike | None = None,
        kv_cache: Sequence[nn.KVCache] | None = None,
    ) -> nn.Tensor:
        """Next-token logits at every position.

        Parameters
        ----------
        ids : array_like of int
            ``(B, T)`` tokens, the new ones only when there is a cache.
        mask : array_like of bool, optional
            Passed to every attention layer, broadcasting to ``(B, H, T, S)``; ``True`` blocks a
            pair, on top of the causal mask.
        kv_cache : sequence of generativeaikit.neural.KVCache, optional
            One cache per block, from :meth:`new_cache`, extended in place; the tokens follow
            the cached ones.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, vocab)`` logits.

        Raises
        ------
        ValueError
            ``kv_cache`` has the wrong number of layers, or learned positions run past
            ``context``.
        """
        if kv_cache is not None and len(kv_cache) != len(self.blocks):
            raise ValueError(f"kv_cache needs {len(self.blocks)} layers, not {len(kv_cache)}")
        offset = 0 if kv_cache is None else kv_cache[0].length
        x = self.embed(ids, offset)
        for i, block in enumerate(self.blocks):
            x = block(x, mask, None if kv_cache is None else kv_cache[i])
        return self._head(x)

    def loss(
        self, ids: npt.ArrayLike, targets: npt.ArrayLike, ignore_index: int | None = None
    ) -> nn.Tensor:
        """The mean next-token cross-entropy.

        Parameters
        ----------
        ids : array_like of int
            ``(B, T)`` tokens.
        targets : array_like of int
            ``(B, T)``, the token that follows each input.
        ignore_index : int, optional
            Targets equal to this value are not scored.

        Returns
        -------
        generativeaikit.neural.Tensor
            The scalar loss in nats.
        """
        logits = self(ids)
        t = np.asarray(targets)
        return nn.cross_entropy(logits.reshape(-1, self.vocab), t.reshape(-1), ignore_index)

    def attention_maps(self, ids: npt.ArrayLike, mask: npt.ArrayLike | None = None) -> Array:
        """The attention weights of every layer.

        Parameters
        ----------
        ids : array_like of int
            ``(B, T)`` tokens.
        mask : array_like of bool, optional
            Passed to every attention layer, as in :meth:`forward`.

        Returns
        -------
        numpy.ndarray
            ``(layers, B, H, T, T)``; the weights of each query sum to 1.
        """
        maps = []
        with nn.no_grad():
            x = self.embed(ids)
            for block in self.blocks:
                maps.append(attention_probs(block.attn, block.attention_input(x), mask))
                x = block(x, mask)
        return np.stack(maps)


def task_targets(tokens: npt.ArrayLike, mask: npt.ArrayLike) -> tuple[Array, Array]:
    """Inputs ``tokens[:, :-1]`` and targets ``tokens[:, 1:]``, ``-1`` where not scored.

    Parameters
    ----------
    tokens : array_like of int
        ``(B, T)`` sequences.
    mask : array_like of bool
        ``(B, T)``, ``True`` at the tokens that are scored.

    Returns
    -------
    inputs : numpy.ndarray
        ``(B, T - 1)`` tokens.
    targets : numpy.ndarray
        ``(B, T - 1)`` next tokens, ``-1`` where not scored.

    Examples
    --------
    >>> x, y = task_targets([[1, 2, 3]], [[False, False, True]])
    >>> x.tolist(), y.tolist()
    ([[1, 2]], [[-1, 3]])
    """
    t, m = np.asarray(tokens), np.asarray(mask, dtype=bool)
    y = np.where(m[:, 1:], t[:, 1:], -1)
    return t[:, :-1], y


def task_loss(model: nn.Module, tokens: npt.ArrayLike, mask: npt.ArrayLike) -> nn.Tensor:
    """Cross-entropy on the masked (answer) positions of a :mod:`generativeaikit.datasets` task.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        A model from tokens ``(B, T)`` to logits ``(B, T, vocab)``.
    tokens : array_like of int
        ``(B, T)`` sequences.
    mask : array_like of bool
        ``(B, T)``, ``True`` at the tokens that are scored.

    Returns
    -------
    generativeaikit.neural.Tensor
        The scalar mean over the scored tokens, in nats.

    Examples
    --------
    >>> lm = TransformerLM(5, 8, 1, 2, context=4)
    >>> round(task_loss(lm, [[0, 1, 2, 3]], [[0, 0, 1, 1]]).item(), 1)
    1.6
    """
    x, y = task_targets(tokens, mask)
    logits = model(x)
    return nn.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), -1)


def loss_by_position(
    model: nn.Module,
    tokens: npt.ArrayLike,
    mask: npt.ArrayLike | None = None,
    attn_mask: npt.ArrayLike | None = None,
) -> PositionLoss:
    """Mean next-token loss and accuracy at each target position over a batch.

    Position ``p`` is the index (in ``tokens``) of the predicted token; positions the
    ``mask`` does not score are ``nan``.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        A model from tokens ``(B, T)`` to logits ``(B, T, vocab)``.
    tokens : array_like of int
        ``(B, T)`` sequences.
    mask : array_like of bool, optional
        ``(B, T)``, ``True`` at the tokens that are scored; by default all of them.
    attn_mask : array_like of bool, optional
        An attention mask for the model, ``True`` where a pair is blocked; it must broadcast
        to ``(B, H, T - 1, T - 1)``, since the last token is not an input.

    Returns
    -------
    generativeaikit.attention.PositionLoss
        The loss and accuracy at positions ``1 .. T - 1``.

    Examples
    --------
    >>> lm = TransformerLM(5, 8, 1, 2, context=4)
    >>> r = loss_by_position(lm, [[0, 1, 2, 3]], [[0, 0, 1, 1]])
    >>> r.positions.tolist(), bool(np.isnan(r.loss[0]))
    ([1, 2, 3], True)
    """
    t = np.asarray(tokens)
    m = np.ones(t.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    x, y = task_targets(t, m)
    with nn.no_grad():
        logits = model(x) if attn_mask is None else model(x, attn_mask)
    z = logits.data
    z = z - z.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    scored = y >= 0
    index = np.asarray(np.maximum(y, 0)[..., None], dtype=np.int64)
    nll = -np.take_along_axis(logp, index, -1)[..., 0]
    hit = (z.argmax(-1) == y).astype(float)
    count = scored.sum(0)
    with np.errstate(invalid="ignore"):
        loss = np.where(count > 0, (nll * scored).sum(0) / count, np.nan)
        acc = np.where(count > 0, (hit * scored).sum(0) / count, np.nan)
    return PositionLoss(np.arange(1, t.shape[1]), loss, acc)


def task_accuracy(model: nn.Module, tokens: npt.ArrayLike, mask: npt.ArrayLike) -> float:
    """The fraction of scored tokens predicted exactly (greedy, teacher-forced).

    Parameters
    ----------
    model : generativeaikit.neural.Module
        A model from tokens ``(B, T)`` to logits ``(B, T, vocab)``.
    tokens : array_like of int
        ``(B, T)`` sequences.
    mask : array_like of bool
        ``(B, T)``, ``True`` at the tokens that are scored.

    Returns
    -------
    float
        Between 0 and 1.

    Examples
    --------
    >>> lm = TransformerLM(5, 8, 1, 2, context=4)
    >>> 0.0 <= task_accuracy(lm, [[0, 1, 2, 3]], [[0, 0, 1, 1]]) <= 1.0
    True
    """
    x, y = task_targets(tokens, mask)
    with nn.no_grad():
        pred = model(x).data.argmax(-1)
    scored = y >= 0
    return float((pred == y)[scored].mean())


def layer_grad_norms(model: TransformerLM, ids: npt.ArrayLike, targets: npt.ArrayLike) -> Array:
    """The gradient norm of each block's parameters for one loss evaluation.

    At initialization pre-LN keeps them level. Post-LN makes them uneven: the norm after
    the first block rescales the small embedding, so that block's gradient dominates,
    and the later blocks' gradients grow toward the output (Xiong et al. 2020, sec. 3).

    Parameters
    ----------
    model : generativeaikit.attention.TransformerLM
        The model; its gradients are cleared before and after.
    ids : array_like of int
        ``(B, T)`` tokens.
    targets : array_like of int
        ``(B, T)``, the token that follows each input.

    Returns
    -------
    numpy.ndarray
        ``(n_layers,)``, the Euclidean norm over all parameters of each block.

    Examples
    --------
    >>> lm = TransformerLM(5, 8, 2, 2, context=4)
    >>> layer_grad_norms(lm, [[0, 1, 2]], [[1, 2, 3]]).shape
    (2,)
    """
    model.zero_grad()
    model.loss(ids, targets).backward()
    norms = [
        np.sqrt(sum(float((p.grad**2).sum()) for p in b.parameters() if p.grad is not None))
        for b in model.blocks
    ]
    model.zero_grad()
    return np.asarray(norms)
