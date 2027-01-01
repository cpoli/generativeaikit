"""Transformer-XL: a transformer that carries its hidden states over to the next segment."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.utils.heads import (
    Array,
    Rng,
    as_generator,
    attention_mask,
    merge_heads,
    split_heads,
)
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["TransformerXL", "XLAttention"]


class XLAttention(nn.Module):
    """Causal attention over a memory and the current segment, with relative positions.

    The score of query ``i`` and key ``j`` splits into content and position,
    ``(q_i + u) . k_j + (q_i + v) . W_R r_{i-j}``, with ``r`` the sinusoid of the distance
    and ``u``, ``v`` learned vectors shared by all positions. Only ``i - j`` enters, so a
    hidden state can be reused from any later segment.

    Parameters
    ----------
    d_model : int
        The model width; must be divisible by ``n_heads``.
    n_heads : int
        The number of heads.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.

    Raises
    ------
    ValueError
        ``n_heads`` does not divide ``d_model``.

    References
    ----------
    Z. Dai et al., "Transformer-XL: attentive language models beyond a fixed-length
    context", *ACL*, 2019, sec. 3.3.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x, memory = nn.Tensor(np.ones((1, 3, 8))), nn.Tensor(np.ones((1, 5, 8)))
    >>> XLAttention(8, 2, rng=0)(x, memory).shape
    (1, 3, 8)
    """

    def __init__(self, d_model: int, n_heads: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(d_model, "d_model", minimum=1)
        _validation.integer(n_heads, "n_heads", minimum=1)
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        gen = as_generator(rng)
        self.d_model, self.n_heads = d_model, n_heads
        self.q = nn.Linear(d_model, d_model, bias=False, rng=gen)
        self.kv = nn.Linear(d_model, 2 * d_model, bias=False, rng=gen)
        self.r = nn.Linear(d_model, d_model, bias=False, rng=gen)
        d = d_model // n_heads
        self.u = nn.Tensor(np.zeros((n_heads, 1, d)), requires_grad=True)
        self.v = nn.Tensor(np.zeros((n_heads, 1, d)), requires_grad=True)
        self.proj = nn.Linear(d_model, d_model, bias=False, rng=gen)

    def forward(self, x: nn.Tensor, memory: nn.Tensor | None = None) -> nn.Tensor:
        """Attend from the segment to the memory and the segment itself.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` current segment.
        memory : generativeaikit.neural.Tensor, optional
            ``(B, M, d_model)`` states that came just before it.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, d_model)`` output.
        """
        H, D = self.n_heads, self.d_model
        full = x if memory is None else nn.concat([memory, x], axis=1)
        T, S = x.shape[1], full.shape[1]
        kv = self.kv(full)
        q, k, v = (split_heads(t, H) for t in (self.q(x), kv[..., :D], kv[..., D:]))
        distance = np.maximum((S - T + np.arange(T))[:, None] - np.arange(S)[None, :], 0)
        r = self.r(nn.Tensor(nn.sinusoidal_positions(S, D)[None]))
        rel = split_heads(r, H)[0][:, distance]  # (H, T, S, d)
        content = (q + self.u) @ k.transpose(0, 1, 3, 2)
        B, _, _, d = q.shape
        position = (rel * (q + self.v).reshape(B, H, T, 1, d)).sum(axis=-1)
        scores = (content + position) * (1.0 / np.sqrt(d))
        mask = attention_mask(T, S - T, True, None)
        assert mask is not None
        scores = nn.masked_fill(scores, np.broadcast_to(mask, scores.shape), -np.inf)
        out: nn.Tensor = self.proj(merge_heads(nn.softmax(scores) @ v))
        return out


class TransformerXL(nn.Module):
    """A decoder that reads a long text segment by segment and remembers the last states.

    After each segment every layer's input is stored without its gradient; the next
    segment attends to it. With ``n_layers`` layers and a memory of ``M`` states the model
    sees about ``n_layers * M`` tokens back, for the training cost of one segment.

    Parameters
    ----------
    vocab : int
        The number of token ids.
    d_model : int
        The model width.
    n_layers : int
        The number of blocks.
    n_heads : int
        The number of attention heads.
    memory : int
        The number of past states ``M`` kept per layer; 0 is an ordinary segmented model.
    seed : int
        The seed of the initial weights.

    References
    ----------
    Z. Dai et al., "Transformer-XL: attentive language models beyond a fixed-length
    context", *ACL*, 2019.

    Examples
    --------
    >>> import numpy as np
    >>> net = TransformerXL(5, 16, 2, 2, memory=6, seed=0)
    >>> logits, mems = net(np.zeros((1, 4), int))
    >>> _, mems = net(np.zeros((1, 4), int), mems)
    >>> logits.shape, [m.shape for m in mems]
    ((1, 4, 5), [(1, 6, 16), (1, 6, 16)])
    """

    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        memory: int,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(vocab, "vocab", minimum=1)
        _validation.integer(n_layers, "n_layers", minimum=1)
        _validation.integer(memory, "memory", minimum=0)
        gen = as_generator(seed)
        self.vocab, self.memory = vocab, memory
        self.tok = nn.Embedding(vocab, d_model, rng=gen, std=1.0 / np.sqrt(d_model))
        self.attn = [XLAttention(d_model, n_heads, rng=gen) for _ in range(n_layers)]
        self.ln1 = [nn.LayerNorm(d_model) for _ in range(n_layers)]
        self.ln2 = [nn.LayerNorm(d_model) for _ in range(n_layers)]
        self.mlp = [nn.MLP([d_model, 4 * d_model, d_model], rng=gen) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model)

    def forward(
        self, ids: npt.ArrayLike, memories: Sequence[nn.Tensor] | None = None
    ) -> tuple[nn.Tensor, list[nn.Tensor]]:
        """Read one segment.

        Parameters
        ----------
        ids : array_like
            ``(B, T)`` token ids of the segment.
        memories : sequence of generativeaikit.neural.Tensor, optional
            The second output of the previous call; ``None`` at the start of a text.

        Returns
        -------
        logits : generativeaikit.neural.Tensor
            ``(B, T, vocab)`` next-token logits.
        memories : list of generativeaikit.neural.Tensor
            One ``(B, <= M, d_model)`` tensor per layer, cut off from the gradient.
        """
        x = self.tok(np.asarray(ids))
        new = []
        for i, attn in enumerate(self.attn):
            old = None if memories is None or not memories[i].shape[1] else memories[i]
            states = x.data if old is None else np.concatenate([old.data, x.data], axis=1)
            new.append(nn.Tensor(states[:, max(0, states.shape[1] - self.memory) :]))
            x = x + attn(self.ln1[i](x), None if old is None else self.ln1[i](old))
            x = x + self.mlp[i](self.ln2[i](x))
        return nn.linear(self.ln_f(x), self.tok.weight.transpose()), new

    def segment_losses(self, tokens: npt.ArrayLike, segment: int) -> tuple[nn.Tensor, Array]:
        """Next-token loss of a text read in segments, the memory passed along.

        Parameters
        ----------
        tokens : array_like
            ``(B, N + 1)`` token ids.
        segment : int
            The number of tokens read at a time.

        Returns
        -------
        loss : generativeaikit.neural.Tensor
            The mean loss, differentiable within each segment.
        per_position : numpy.ndarray
            ``(N,)`` loss at each position, averaged over the batch.
        """
        _validation.integer(segment, "segment", minimum=1)
        t = np.asarray(tokens)
        n = t.shape[1] - 1
        mems: list[nn.Tensor] | None = None
        parts, per = [], []
        for s in range(0, n, segment):
            x, y = t[:, s : min(s + segment, n)], t[:, s + 1 : s + segment + 1]
            logits, mems = self(x, mems)
            logp = nn.log_softmax(logits)
            nll = -logp[np.arange(len(y))[:, None], np.arange(y.shape[1])[None, :], y]
            parts.append(nll.sum())
            per.append(nll.data.mean(0))
        total = parts[0]
        for p in parts[1:]:
            total = total + p
        return total * (1.0 / (n * t.shape[0])), np.concatenate(per)
