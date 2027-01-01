"""Attention before transformers: an RNN decoder that looks back at every encoder state.

:class:`AdditiveAttention` (Bahdanau et al. 2014) and :class:`MultiplicativeAttention`
(Luong et al. 2015) score one decoder query against encoder keys;
:class:`Seq2SeqAttention` puts either inside a GRU encoder-decoder.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.attention.utils.heads import Array, Rng, as_generator
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["AdditiveAttention", "MultiplicativeAttention", "Seq2SeqAttention"]

SCORES = ("dot", "general", "location")
SEQ2SEQ_SCORES = ("additive", *SCORES, "none")


def _weighted(
    scores: nn.Tensor, keys: nn.Tensor, mask: npt.ArrayLike | None
) -> tuple[nn.Tensor, nn.Tensor]:
    if mask is not None:
        scores = nn.masked_fill(
            scores, np.broadcast_to(np.asarray(mask, bool), scores.shape), -np.inf
        )
    w = nn.softmax(scores)
    B, S = w.shape
    context = (w.reshape(B, 1, S) @ keys).reshape(B, keys.shape[-1])
    return context, w


class AdditiveAttention(nn.Module):
    """Score ``v . tanh(W_q q + W_k k_j)``: a one-hidden-layer network per key.

    ``forward(query (B, d_query), keys (B, S, d_key), mask=None)`` returns the context
    ``sum_j a_j k_j`` ``(B, d_key)`` and the weights ``a`` ``(B, S)``; ``mask`` ``(B, S)``
    blocks keys where ``True``.

    Parameters
    ----------
    d_query : int
        The size of a query.
    d_key : int
        The size of a key.
    d_hidden : int
        The width of the hidden ``tanh`` layer.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.

    References
    ----------
    D. Bahdanau, K. Cho and Y. Bengio, "Neural machine translation by jointly learning
    to align and translate", arXiv:1409.0473, 2014 (*ICLR* 2015), eq. 6 and app. A.1.2.

    Examples
    --------
    >>> att = AdditiveAttention(3, 4, 5, rng=0)
    >>> c, w = att(nn.Tensor(np.zeros((2, 3))), nn.Tensor(np.ones((2, 6, 4))))
    >>> c.shape, np.allclose(w.data.sum(-1), 1.0)
    ((2, 4), True)
    """

    def __init__(self, d_query: int, d_key: int, d_hidden: int, rng: Rng = DEFAULT_SEED) -> None:
        super().__init__()
        gen = as_generator(rng)
        self.w_q = nn.Linear(d_query, d_hidden, bias=False, rng=gen)
        self.w_k = nn.Linear(d_key, d_hidden, bias=False, rng=gen)
        self.v = nn.Linear(d_hidden, 1, bias=False, rng=gen)

    def forward(
        self, query: nn.Tensor, keys: nn.Tensor, mask: npt.ArrayLike | None = None
    ) -> tuple[nn.Tensor, nn.Tensor]:
        """Context and weights for one query per batch row.

        Parameters
        ----------
        query : generativeaikit.neural.Tensor
            ``(B, d_query)``, one query per batch row.
        keys : generativeaikit.neural.Tensor
            ``(B, S, d_key)``, which also serve as the values.
        mask : array_like of bool, optional
            ``(B, S)``, ``True`` where a key is hidden, for instance padding.

        Returns
        -------
        context : generativeaikit.neural.Tensor
            ``(B, d_key)``, the weighted sum of the keys.
        weights : generativeaikit.neural.Tensor
            ``(B, S)``, each row summing to 1.
        """
        B, S, _ = keys.shape
        h = nn.tanh(self.w_k(keys) + self.w_q(query).reshape(B, 1, -1))
        return _weighted(self.v(h).reshape(B, S), keys, mask)


class MultiplicativeAttention(nn.Module):
    """Luong's scores: ``q . k`` (dot), ``q W k`` (general) or ``W_a q`` (location only).

    Parameters
    ----------
    d_query, d_key : int
        The sizes of a query and of a key, equal for ``"dot"``.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.
    score : {"dot", "general", "location"}
        The score function (default ``"general"``).
    max_len : int, optional
        The largest number of keys, required by ``"location"``.

    Raises
    ------
    ValueError
        ``score`` is unknown, ``"dot"`` is given two different sizes, or ``"location"``
        is given no ``max_len``.

    References
    ----------
    M.-T. Luong, H. Pham and C. D. Manning, "Effective approaches to attention-based
    neural machine translation", *EMNLP*, 2015, eq. 8.

    Examples
    --------
    >>> att = MultiplicativeAttention(4, 4, score="dot")
    >>> _, w = att(nn.Tensor(np.array([[1.0, 0, 0, 0]])), nn.Tensor(np.eye(4)[None] * 50))
    >>> int(w.data.argmax())
    0
    """

    def __init__(
        self,
        d_query: int,
        d_key: int,
        rng: Rng = DEFAULT_SEED,
        score: str = "general",
        max_len: int | None = None,
    ) -> None:
        super().__init__()
        if score not in SCORES:
            raise ValueError(f"score must be one of {SCORES}, not {score!r}")
        if score == "dot" and d_query != d_key:
            raise ValueError("dot scores need d_query == d_key")
        if score == "location":
            if max_len is None:
                raise ValueError("location scores need max_len")
            _validation.integer(max_len, "max_len", minimum=1)
        gen = as_generator(rng)
        self.score = score
        self.w: nn.Linear | None = None
        if score == "general":
            self.w = nn.Linear(d_key, d_query, bias=False, rng=gen)
        elif score == "location":
            self.w = nn.Linear(d_query, int(max_len), bias=False, rng=gen)  # type: ignore[arg-type]

    def forward(
        self, query: nn.Tensor, keys: nn.Tensor, mask: npt.ArrayLike | None = None
    ) -> tuple[nn.Tensor, nn.Tensor]:
        """Context and weights for one query per batch row.

        Parameters
        ----------
        query : generativeaikit.neural.Tensor
            ``(B, d_query)``, one query per batch row.
        keys : generativeaikit.neural.Tensor
            ``(B, S, d_key)``, which also serve as the values.
        mask : array_like of bool, optional
            ``(B, S)``, ``True`` where a key is hidden, for instance padding.

        Returns
        -------
        context : generativeaikit.neural.Tensor
            ``(B, d_key)``, the weighted sum of the keys.
        weights : generativeaikit.neural.Tensor
            ``(B, S)``, each row summing to 1.
        """
        B, S, _ = keys.shape
        if self.score == "location":
            assert self.w is not None
            scores = self.w(query)[:, :S]
        else:
            k = keys if self.w is None else self.w(keys)
            scores = (k @ query.reshape(B, -1, 1)).reshape(B, S)
        return _weighted(scores, keys, mask)


class Seq2SeqAttention(nn.Module):
    """A GRU encoder-decoder with optional attention, trained with teacher forcing.

    ``score="additive"`` follows Bahdanau et al.: the context computed from the previous
    decoder state is fed into the decoder RNN. The Luong scores compute the context from
    the current state and combine ``tanh(W_c [c; h])`` before the output layer;
    ``"none"`` decodes from the final encoder state alone, the fixed-length bottleneck
    attention removed.

    Parameters
    ----------
    vocab : int
        Token ids ``0 .. vocab - 1``; id ``vocab`` is the start-of-output token.
    hidden : int
        The size of the embeddings and of both GRU states.
    rng : numpy.random.Generator or int
        The generator, or the seed, of the initial weights.
    score : {"additive", "dot", "general", "location", "none"}
        The score function (default ``"additive"``).
    max_len : int, optional
        The longest source sequence, required by ``"location"``.

    Raises
    ------
    ValueError
        ``score`` is unknown, or ``"location"`` is given no ``max_len``.

    Examples
    --------
    >>> m = Seq2SeqAttention(5, 8, rng=0)
    >>> m(np.zeros((2, 4), dtype=int), np.zeros((2, 3), dtype=int)).shape
    (2, 3, 5)
    """

    def __init__(
        self,
        vocab: int,
        hidden: int,
        rng: Rng = DEFAULT_SEED,
        score: str = "additive",
        max_len: int | None = None,
    ) -> None:
        super().__init__()
        if score not in SEQ2SEQ_SCORES:
            raise ValueError(f"score must be one of {SEQ2SEQ_SCORES}, not {score!r}")
        _validation.integer(vocab, "vocab", minimum=1)
        _validation.integer(hidden, "hidden", minimum=1)
        gen = as_generator(rng)
        self.vocab, self.hidden, self.score = vocab, hidden, score
        self.embed = nn.Embedding(vocab + 1, hidden, rng=gen)
        self.encoder = nn.GRUCell(hidden, hidden, rng=gen)
        self.attn: nn.Module | None = None
        self.combine: nn.Linear | None = None
        d_in, d_out = hidden, hidden
        if score == "additive":
            self.attn = AdditiveAttention(hidden, hidden, hidden, rng=gen)
            d_in, d_out = 2 * hidden, 2 * hidden
        elif score != "none":
            self.attn = MultiplicativeAttention(hidden, hidden, gen, score, max_len)
            self.combine = nn.Linear(2 * hidden, hidden, bias=False, rng=gen)
        self.decoder = nn.GRUCell(d_in, hidden, rng=gen)
        self.out = nn.Linear(d_out, vocab, rng=gen)

    def encode(self, src: npt.ArrayLike) -> nn.Tensor:
        """Run the encoder over the source.

        Parameters
        ----------
        src : array_like of int
            ``(B, S)`` source tokens.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, S, hidden)``, the encoder state after each source token.
        """
        x = self.embed(np.asarray(src))
        h, states = None, []
        for t in range(x.shape[1]):
            h = self.encoder(x[:, t], h)
            states.append(h)
        return nn.stack(states, axis=1)

    def _step(
        self, y_prev: Array, h: nn.Tensor, keys: nn.Tensor
    ) -> tuple[nn.Tensor, nn.Tensor, nn.Tensor | None]:
        e = self.embed(y_prev)
        if self.score == "none":
            h = self.decoder(e, h)
            return self.out(h), h, None
        assert self.attn is not None
        if self.score == "additive":
            c, w = self.attn(h, keys)
            h = self.decoder(nn.concat([e, c], axis=-1), h)
            return self.out(nn.concat([h, c], axis=-1)), h, w
        assert self.combine is not None
        h = self.decoder(e, h)
        c, w = self.attn(h, keys)
        return self.out(nn.tanh(self.combine(nn.concat([c, h], axis=-1)))), h, w

    def _run(self, src: npt.ArrayLike, tgt_in: Array) -> tuple[nn.Tensor, list[nn.Tensor | None]]:
        keys = self.encode(src)
        h = keys[:, -1]
        logits, weights = [], []
        for t in range(tgt_in.shape[1]):
            z, h, w = self._step(tgt_in[:, t], h, keys)
            logits.append(z)
            weights.append(w)
        return nn.stack(logits, axis=1), weights

    def shift(self, tgt: npt.ArrayLike) -> Array:
        """Decoder inputs: the start token followed by ``tgt[:, :-1]``.

        Parameters
        ----------
        tgt : array_like of int
            ``(B, T)`` target tokens.

        Returns
        -------
        numpy.ndarray
            ``(B, T)`` decoder inputs.
        """
        t = np.asarray(tgt)
        out: Array = np.concatenate([np.full((t.shape[0], 1), self.vocab), t[:, :-1]], axis=1)
        return out

    def forward(self, src: npt.ArrayLike, tgt_in: npt.ArrayLike) -> nn.Tensor:
        """Next-token logits given the source and the decoder inputs.

        Parameters
        ----------
        src : array_like of int
            ``(B, S)`` source tokens.
        tgt_in : array_like of int
            ``(B, T)`` decoder inputs, the targets moved right by one (see :meth:`shift`).

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, vocab)`` logits.
        """
        return self._run(src, np.asarray(tgt_in))[0]

    def loss(self, src: npt.ArrayLike, tgt: npt.ArrayLike) -> nn.Tensor:
        """Teacher-forced cross-entropy of the target.

        Parameters
        ----------
        src : array_like of int
            ``(B, S)`` source tokens.
        tgt : array_like of int
            ``(B, T)`` target tokens.

        Returns
        -------
        generativeaikit.neural.Tensor
            The scalar mean over every target token, in nats.
        """
        logits = self(src, self.shift(tgt))
        return nn.cross_entropy(logits.reshape(-1, self.vocab), np.asarray(tgt).reshape(-1))

    def alignments(self, src: npt.ArrayLike, tgt: npt.ArrayLike) -> Array:
        """The attention weights while teacher-forcing the target.

        Parameters
        ----------
        src : array_like of int
            ``(B, S)`` source tokens.
        tgt : array_like of int
            ``(B, T)`` target tokens.

        Returns
        -------
        numpy.ndarray
            ``(B, T, S)``, the weight of each source token for each target token.

        Raises
        ------
        ValueError
            The model has no attention (``score="none"``).
        """
        if self.attn is None:
            raise ValueError("a score='none' model has no alignments")
        with nn.no_grad():
            _, weights = self._run(src, self.shift(tgt))
        return np.stack([w.data for w in weights if w is not None], axis=1)

    def translate(self, src: npt.ArrayLike, steps: int) -> npt.NDArray[np.int64]:
        """Decode greedily, feeding each prediction back in.

        Parameters
        ----------
        src : array_like of int
            ``(B, S)`` source tokens.
        steps : int
            The number of tokens to produce; there is no end-of-output token.

        Returns
        -------
        numpy.ndarray
            ``(B, steps)`` predicted tokens.
        """
        _validation.integer(steps, "steps", minimum=1)
        s = np.asarray(src)
        y = np.full(s.shape[0], self.vocab)
        out = []
        with nn.no_grad():
            keys = self.encode(s)
            h = keys[:, -1]
            for _ in range(steps):
                z, h, _ = self._step(y, h, keys)
                y = z.data.argmax(-1)
                out.append(y)
        return np.stack(out, axis=1).astype(np.int64)
