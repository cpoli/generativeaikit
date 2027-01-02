"""The small Transformer that every pretraining objective shares."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import FloatArray, IntArray, SpecialTokens

__all__ = ["TinyTransformer", "special_tokens"]


def special_tokens(base: int, n_sentinels: int = 8) -> SpecialTokens:
    """Append ``[MASK]``, the three fill-in-the-middle tokens and ``n_sentinels`` T5
    sentinels after a vocabulary of ``base`` symbols.

    Parameters
    ----------
    base
        Size of the base vocabulary, whose ids are ``0 .. base - 1``.
    n_sentinels
        Number of span sentinels.

    Returns
    -------
    generativeaikit.pretraining.core.base.SpecialTokens
        Their ids, from ``base`` up: mask, prefix, suffix, middle, then the sentinels.

    Examples
    --------
    >>> s = generativeaikit.pretraining.special_tokens(84, n_sentinels=2)
    >>> s.mask, s.middle, s.sentinels, s.size
    (84, 87, (88, 89), 90)
    """
    _validation.integer(base, "base", minimum=1)
    _validation.integer(n_sentinels, "n_sentinels")
    return SpecialTokens(
        base, base, base + 1, base + 2, base + 3, tuple(range(base + 4, base + 4 + n_sentinels))
    )


class TinyTransformer(nn.Module):
    """A pre-LN Transformer with ``n_future`` output heads, causal or bidirectional.

    Token and learned position embeddings feed a stack of ``n_layers`` blocks
    (:class:`~generativeaikit.neural.TransformerBlock`) and a final layer norm. Head ``j``
    projects to ``out`` classes (the vocabulary by default); with ``n_future > 1`` the
    heads share the trunk and predict ``1 .. n_future`` tokens ahead (Gloeckle et al.
    2024). ``causal=False`` gives a BERT-style encoder.

    Parameters
    ----------
    vocab : int
        Vocabulary size, counting any special tokens.
    d_model : int
        Width of the embeddings and hidden states; a multiple of ``n_heads``.
    n_layers : int
        Number of Transformer blocks.
    n_heads : int
        Attention heads per block.
    context : int
        Longest input, in tokens.
    causal : bool
        Let each position attend only to itself and earlier ones.
    out : int, optional
        Classes per head; ``vocab`` by default (1 gives ELECTRA's discriminator).
    n_future : int
        Number of output heads.
    seed : int
        Seed of the initial weights.

    References
    ----------
    A. Radford et al., "Improving language understanding by generative pre-training",
    OpenAI, 2018; J. Devlin et al., "BERT", *NAACL*, 2019.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> m = pt.TinyTransformer(10, 8, 1, 2, 6, causal=False, seed=0)
    >>> m(np.zeros((2, 6), dtype=int)).shape
    (2, 6, 10)
    """

    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        context: int,
        causal: bool = True,
        out: int | None = None,
        n_future: int = 1,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        for value, name in [(vocab, "vocab"), (n_layers, "n_layers"), (context, "context")]:
            _validation.integer(value, name, minimum=1)
        _validation.integer(n_future, "n_future", minimum=1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.vocab, self.context, self.causal = vocab, context, causal
        self.out = vocab if out is None else out
        _validation.integer(self.out, "out", minimum=1)
        self.tok = nn.Embedding(vocab, d_model, rng=rng)
        self.pos = nn.Embedding(context, d_model, rng=rng)
        self.blocks = [
            nn.TransformerBlock(d_model, n_heads, rng=rng, causal=causal) for _ in range(n_layers)
        ]
        self.ln_f = nn.LayerNorm(d_model)
        self.heads = [
            nn.Linear(d_model, self.out, bias=False, rng=rng, init=_small) for _ in range(n_future)
        ]

    def features(self, ids: IntArray) -> nn.Tensor:
        """The final hidden states ``(B, T, d_model)``.

        Parameters
        ----------
        ids
            ``(B, T)`` token ids, with ``T`` at most ``context``.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, d_model)`` hidden states after the final layer norm.

        Raises
        ------
        ValueError
            ``ids`` is longer than ``context``.
        """
        _validation.array(ids, "ids", ndim=2, kind="iu")
        T = ids.shape[1]
        if self.context < T:
            raise ValueError(f"{T} positions exceed the context {self.context}")
        x = self.tok(ids) + self.pos(np.arange(T))
        for block in self.blocks:
            x = block(x)
        out: nn.Tensor = self.ln_f(x)
        return out

    def forward(self, ids: IntArray) -> nn.Tensor:
        """Logits ``(B, T, out)`` of the first head.

        Parameters
        ----------
        ids
            ``(B, T)`` token ids, with ``T`` at most ``context``.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, out)`` logits.
        """
        out: nn.Tensor = self.heads[0](self.features(ids))
        return out

    def all_heads(self, ids: IntArray) -> list[nn.Tensor]:
        """Logits ``(B, T, out)`` of every head, nearest future first.

        Parameters
        ----------
        ids
            ``(B, T)`` token ids, with ``T`` at most ``context``.

        Returns
        -------
        list of generativeaikit.neural.Tensor
            ``n_future`` logits of shape ``(B, T, out)``; entry ``j`` predicts ``j + 1``
            tokens ahead.
        """
        h = self.features(ids)
        return [head(h) for head in self.heads]


def _small(shape: Sequence[int], rng: np.random.Generator) -> FloatArray:
    return nn.init_normal(shape, rng, std=0.02)
