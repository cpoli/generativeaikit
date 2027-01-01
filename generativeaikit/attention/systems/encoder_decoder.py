"""The transformer as published: an encoder, a decoder and the cross-attention between them."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.systems.self_attention import SelfAttention
from generativeaikit.attention.utils.heads import (
    Array,
    BoolArray,
    Rng,
    as_generator,
    attend,
    merge_heads,
    probabilities,
    split_heads,
)
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["CrossAttention", "EncoderDecoder"]


class CrossAttention(nn.Module):
    """Multi-head attention with queries from one sequence, keys and values from another.

    Parameters
    ----------
    d_model : int
        The width of both sequences; must be divisible by ``n_heads``.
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
    A. Vaswani et al., "Attention is all you need", *NeurIPS*, 2017, sec. 3.2.3.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x, memory = nn.Tensor(np.ones((1, 2, 8))), nn.Tensor(np.ones((1, 5, 8)))
    >>> CrossAttention(8, 2, rng=0)(x, memory).shape
    (1, 2, 8)
    """

    def __init__(self, d_model: int, n_heads: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(d_model, "d_model", minimum=1)
        _validation.integer(n_heads, "n_heads", minimum=1)
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        gen = as_generator(rng)
        self.d_model, self.n_heads = d_model, n_heads
        self.q = nn.Linear(d_model, d_model, rng=gen)
        self.kv = nn.Linear(d_model, 2 * d_model, rng=gen)
        self.proj = nn.Linear(d_model, d_model, rng=gen)

    def _project(self, x: nn.Tensor, memory: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor]:
        kv = self.kv(memory)
        k, v = kv[..., : self.d_model], kv[..., self.d_model :]
        H = self.n_heads
        return split_heads(self.q(x), H), split_heads(k, H), split_heads(v, H)

    @staticmethod
    def _mask(memory_mask: npt.ArrayLike | None) -> BoolArray | None:
        return None if memory_mask is None else np.asarray(memory_mask, bool)[:, None, None, :]

    def forward(
        self, x: nn.Tensor, memory: nn.Tensor, memory_mask: npt.ArrayLike | None = None
    ) -> nn.Tensor:
        """Read the memory once per query.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` query sequence.
        memory : generativeaikit.neural.Tensor
            ``(B, S, d_model)`` sequence to read.
        memory_mask : array_like, optional
            ``(B, S)``, ``True`` at memory positions to hide, such as padding.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, d_model)`` output.
        """
        q, k, v = self._project(x, memory)
        out: nn.Tensor = self.proj(merge_heads(attend(q, k, v, self._mask(memory_mask))))
        return out

    def probs(
        self, x: nn.Tensor, memory: nn.Tensor, memory_mask: npt.ArrayLike | None = None
    ) -> Array:
        """The attention weights.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(B, T, d_model)`` query sequence.
        memory : generativeaikit.neural.Tensor
            ``(B, S, d_model)`` sequence to read.
        memory_mask : array_like, optional
            ``(B, S)``, ``True`` at memory positions to hide.

        Returns
        -------
        numpy.ndarray
            ``(B, H, T, S)`` weights; each row sums to one over the memory.
        """
        with nn.no_grad():
            q, k, _ = self._project(x, memory)
        return probabilities(q.data, k.data, self._mask(memory_mask))


class _EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads, rng=rng, causal=False)
        self.mlp = nn.MLP([d_model, 4 * d_model, d_model], activation="relu", rng=rng)

    def forward(self, x: nn.Tensor, mask: BoolArray | None) -> nn.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        out: nn.Tensor = x + self.mlp(self.ln2(x))
        return out


class _DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.attn = SelfAttention(d_model, n_heads, rng=rng)
        self.cross = CrossAttention(d_model, n_heads, rng=rng)
        self.mlp = nn.MLP([d_model, 4 * d_model, d_model], activation="relu", rng=rng)

    def forward(self, y: nn.Tensor, memory: nn.Tensor, mask: npt.ArrayLike | None) -> nn.Tensor:
        y = y + self.attn(self.ln1(y))
        y = y + self.cross(self.ln2(y), memory, mask)
        out: nn.Tensor = y + self.mlp(self.ln3(y))
        return out


class EncoderDecoder(nn.Module):
    """The sequence-to-sequence transformer of Vaswani et al., with pre-layer normalization.

    The encoder's self-attention sees the whole source. Each decoder layer runs causal
    self-attention over the target so far, then cross-attention into the encoder output.
    Positions are the fixed sinusoids, and the output layer is tied to the embedding.

    Parameters
    ----------
    vocab : int
        The number of token ids, shared by source and target. A start token is added.
    d_model : int
        The model width.
    n_layers : int
        The number of encoder layers, and of decoder layers.
    n_heads : int
        The number of attention heads.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.

    References
    ----------
    A. Vaswani et al., "Attention is all you need", *NeurIPS*, 2017, fig. 1.

    Examples
    --------
    >>> import numpy as np
    >>> net = EncoderDecoder(8, 16, 1, 2, rng=0)
    >>> src = np.array([[1, 2, 3, 4]])
    >>> net(src, net.shift([[4, 3]])).shape, net.translate(src, 3).shape
    ((1, 2, 8), (1, 3))
    """

    def __init__(
        self, vocab: int, d_model: int, n_layers: int, n_heads: int, rng: Rng = DEFAULT_SEED
    ) -> None:
        super().__init__()
        _validation.integer(vocab, "vocab", minimum=1)
        _validation.integer(n_layers, "n_layers", minimum=1)
        gen = as_generator(rng)
        self.vocab, self.d_model = vocab, d_model
        self.tok = nn.Embedding(vocab + 1, d_model, rng=gen, std=1.0 / np.sqrt(d_model))
        self.encoder = [_EncoderLayer(d_model, n_heads, gen) for _ in range(n_layers)]
        self.decoder = [_DecoderLayer(d_model, n_heads, gen) for _ in range(n_layers)]
        self.ln_enc, self.ln_dec = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def _embed(self, ids: npt.ArrayLike) -> nn.Tensor:
        t = np.asarray(ids)
        table = nn.sinusoidal_positions(t.shape[1], self.d_model) / np.sqrt(self.d_model)
        out: nn.Tensor = self.tok(t) + table
        return out

    def encode(self, src: npt.ArrayLike, src_mask: npt.ArrayLike | None = None) -> nn.Tensor:
        """The encoder output that the decoder reads.

        Parameters
        ----------
        src : array_like
            ``(B, S)`` source ids.
        src_mask : array_like, optional
            ``(B, S)``, ``True`` at padding.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, S, d_model)`` memory.
        """
        mask = CrossAttention._mask(src_mask)
        x = self._embed(src)
        for layer in self.encoder:
            x = layer(x, mask)
        out: nn.Tensor = self.ln_enc(x)
        return out

    def _decode(
        self, tgt_in: npt.ArrayLike, memory: nn.Tensor, mask: npt.ArrayLike | None
    ) -> nn.Tensor:
        y = self._embed(tgt_in)
        for layer in self.decoder:
            y = layer(y, memory, mask)
        return nn.linear(self.ln_dec(y), self.tok.weight[: self.vocab].transpose())

    def shift(self, tgt: npt.ArrayLike) -> Array:
        """The decoder input: the target moved right by one, behind a start token.

        Parameters
        ----------
        tgt : array_like
            ``(B, T)`` target ids.

        Returns
        -------
        numpy.ndarray
            ``(B, T)`` ids whose first column is the start token ``vocab``.
        """
        t = np.asarray(tgt)
        out: Array = np.concatenate([np.full((t.shape[0], 1), self.vocab), t[:, :-1]], axis=1)
        return out

    def forward(
        self, src: npt.ArrayLike, tgt_in: npt.ArrayLike, src_mask: npt.ArrayLike | None = None
    ) -> nn.Tensor:
        """Logits of every target token given the source and the earlier targets.

        Parameters
        ----------
        src : array_like
            ``(B, S)`` source ids.
        tgt_in : array_like
            ``(B, T)`` decoder input, from :meth:`shift`.
        src_mask : array_like, optional
            ``(B, S)``, ``True`` at source padding.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, vocab)`` logits.
        """
        return self._decode(tgt_in, self.encode(src, src_mask), src_mask)

    def loss(self, src: npt.ArrayLike, tgt: npt.ArrayLike) -> nn.Tensor:
        """The mean cross-entropy of the target given the source.

        Parameters
        ----------
        src, tgt : array_like
            ``(B, S)`` source and ``(B, T)`` target ids.

        Returns
        -------
        generativeaikit.neural.Tensor
            The scalar loss.
        """
        logits = self(src, self.shift(tgt))
        return nn.cross_entropy(logits.reshape(-1, self.vocab), np.asarray(tgt).reshape(-1))

    def translate(self, src: npt.ArrayLike, steps: int) -> npt.NDArray[np.int64]:
        """Decode greedily, encoding the source once.

        Parameters
        ----------
        src : array_like
            ``(B, S)`` source ids.
        steps : int
            The number of target tokens.

        Returns
        -------
        numpy.ndarray
            ``(B, steps)`` token ids.
        """
        _validation.integer(steps, "steps", minimum=1)
        s = np.asarray(src)
        y = np.full((s.shape[0], 1), self.vocab)
        with nn.no_grad():
            memory = self.encode(s)
            for _ in range(steps):
                z = self._decode(y, memory, None).data[:, -1]
                y = np.concatenate([y, z.argmax(-1)[:, None]], axis=1)
        return y[:, 1:].astype(np.int64)

    def cross_attention(self, src: npt.ArrayLike, tgt: npt.ArrayLike) -> Array:
        """The cross-attention weights of every decoder layer.

        Parameters
        ----------
        src, tgt : array_like
            ``(B, S)`` source and ``(B, T)`` target ids.

        Returns
        -------
        numpy.ndarray
            ``(n_layers, B, H, T, S)`` weights.
        """
        maps = []
        with nn.no_grad():
            memory = self.encode(src)
            y = self._embed(self.shift(tgt))
            for layer in self.decoder:
                z = y + layer.attn(layer.ln1(y))
                maps.append(layer.cross.probs(layer.ln2(z), memory))
                y = layer(y, memory, None)
        return np.stack(maps)
