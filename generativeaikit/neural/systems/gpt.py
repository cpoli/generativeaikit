"""``TinyGPT``: the reference decoder-only Transformer that every domain trains."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.core import ops
from generativeaikit.neural.core.base import GPTConfig
from generativeaikit.neural.core.tensor import Array, Tensor, no_grad
from generativeaikit.neural.systems import functional as F
from generativeaikit.neural.systems.attention import KVCache, TransformerBlock, sinusoidal_positions
from generativeaikit.neural.systems.init import init_normal
from generativeaikit.neural.systems.layers import Embedding, LayerNorm, Linear
from generativeaikit.neural.systems.module import Module

__all__ = ["SMALL_100K", "TINY_25K", "TinyGPT", "sample_logits"]

TINY_25K = GPTConfig(vocab=84, d_model=32, n_layers=2, n_heads=4, context=32)
"""GPTConfig: 25k non-embedding parameters (29k in all), Shakespeare characters (D6 tests)."""

SMALL_100K = GPTConfig(vocab=84, d_model=64, n_layers=2, n_heads=4, context=64)
"""GPTConfig: 100k non-embedding parameters (109k in all), the D6 gallery ceiling."""


def sample_logits(logits: Array, temperature: float, rng: np.random.Generator) -> int:
    """Draw one token id from ``softmax(logits / temperature)``; ``temperature=0`` is argmax.

    Uses one uniform draw and the inverse CDF, so a fixed ``rng`` gives a fixed sample.

    Parameters
    ----------
    logits : numpy.ndarray
        Unnormalized log-probabilities, of shape ``(vocab,)``.
    temperature : float
        Divides the logits; 0 takes the most likely token.
    rng : numpy.random.Generator
        Source of the random draw.

    Returns
    -------
    int
        The sampled token.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.sample_logits(np.array([0.0, 3.0, 1.0]), 0.0, np.random.default_rng(0))
    1
    """
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature must be a real number")
    if not 0 <= temperature < float("inf"):
        raise ValueError("temperature must be non-negative and finite")
    if temperature == 0:
        return int(np.argmax(logits))
    z = (logits - logits.max()) / temperature
    cdf = np.cumsum(np.exp(z))
    return int(min(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"), len(cdf) - 1))


class TinyGPT(Module):
    """A GPT-2-style decoder: token and position embeddings, pre-LN blocks, a tied head.

    Parameters
    ----------
    vocab, d_model, n_layers, n_heads, context : int
        The shape (see :class:`~generativeaikit.neural.GPTConfig`).
    seed : int
        Seed of the initial weights.
    positions : {"learned", "sinusoidal"}
        Learned position embeddings (GPT-2) or the fixed codes of
        :func:`~generativeaikit.neural.sinusoidal_positions`.
    tie_weights : bool
        Use the token embedding as the output projection (Press & Wolf 2017).

    Notes
    -----
    Weights start as ``N(0, 0.02^2)``; the two projections that write into the residual
    stream in each block are scaled by ``1 / sqrt(2 n_layers)`` (Radford et al. 2019).

    References
    ----------
    A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever, "Language models are
    unsupervised multitask learners", OpenAI, 2019; O. Press and L. Wolf, "Using the output
    embedding to improve language models", *EACL*, 2017.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> gpt = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
    >>> gpt(np.zeros((2, 5), dtype=int)).shape
    (2, 5, 84)
    >>> gpt.non_embedding_parameters()
    25472
    """

    def __init__(
        self,
        vocab: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        context: int,
        seed: int = DEFAULT_SEED,
        positions: str = "learned",
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        for value, name in [(vocab, "vocab"), (d_model, "d_model"), (n_layers, "n_layers")]:
            _validation.integer(value, name, minimum=1)
        _validation.integer(n_heads, "n_heads", minimum=1)
        _validation.integer(context, "context", minimum=1)
        _validation.seed(seed)
        if positions not in ("learned", "sinusoidal"):
            raise ValueError('positions must be "learned" or "sinusoidal"')
        rng = np.random.default_rng(seed)
        self.config = GPTConfig(vocab, d_model, n_layers, n_heads, context)
        self.positions = positions
        self.tok = Embedding(vocab, d_model, rng=rng)
        self.pos = Embedding(context, d_model, rng=rng) if positions == "learned" else None
        self._pos_table = sinusoidal_positions(context, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, rng=rng) for _ in range(n_layers)]
        self.ln_f = LayerNorm(d_model)
        self.head = None if tie_weights else Linear(d_model, vocab, bias=False, rng=rng)
        for name, t in self.named_parameters():
            if name.endswith("weight") and t.ndim == 2:
                std = 0.02 / np.sqrt(2 * n_layers) if _residual(name) else 0.02
                t.data[...] = init_normal(t.shape, rng, std)

    @classmethod
    def from_config(cls, config: GPTConfig, seed: int = DEFAULT_SEED) -> TinyGPT:
        """Build a model of the given shape, such as :data:`TINY_25K`.

        Parameters
        ----------
        config : GPTConfig
            Sizes of the model.
        seed : int, optional
            Seed for the initial weights. Defaults to ``DEFAULT_SEED``.

        Returns
        -------
        TinyGPT
            A new, untrained model.
        """
        return cls(
            config.vocab, config.d_model, config.n_layers, config.n_heads, config.context, seed
        )

    def non_embedding_parameters(self) -> int:
        """Parameters outside the token and position embeddings (Kaplan et al. 2020).

        Returns
        -------
        int
            Number of scalar parameters outside the embeddings.
        """
        return sum(t.size for n, t in self.named_parameters() if not n.startswith(("tok.", "pos.")))

    def new_cache(self) -> list[KVCache]:
        """One empty :class:`~generativeaikit.neural.KVCache` per block.

        Returns
        -------
        list of KVCache
            One empty cache per block.
        """
        return [KVCache() for _ in self.blocks]

    def forward(self, ids: Array, kv_cache: Sequence[KVCache] | None = None) -> Tensor:
        """Logits ``(B, T, vocab)`` for integer ``ids`` ``(B, T)``.

        With ``kv_cache``, ``ids`` are the positions after the cached ones.

        Parameters
        ----------
        ids : array_like of int
            Tokens, of shape ``(batch, time)``.
        kv_cache : list of KVCache, optional
            Caches from :meth:`new_cache`, extended in place. `ids` then holds only the new tokens.

        Returns
        -------
        Tensor
            Logits for the next token, of shape ``(batch, time, vocab)``.

        Raises
        ------
        ValueError
            The sequence (with the cache) is longer than ``context``, or the cache has the
            wrong number of layers.
        """
        _validation.array(ids, "ids", ndim=2, kind="iu")
        if kv_cache is not None and len(kv_cache) != len(self.blocks):
            raise ValueError(f"kv_cache needs {len(self.blocks)} layers, not {len(kv_cache)}")
        offset = 0 if kv_cache is None else kv_cache[0].length
        T = ids.shape[1]
        if offset + T > self.config.context:
            raise ValueError(f"{offset + T} positions exceed the context {self.config.context}")
        where = np.arange(offset, offset + T)
        x = self.tok(ids)
        x = x + (self._pos_table[where] if self.pos is None else self.pos(where))
        for i, block in enumerate(self.blocks):
            x = block(x, None, None if kv_cache is None else kv_cache[i])
        x = self.ln_f(x)
        if self.head is None:
            return F.linear(x, self.tok.weight.transpose())
        out: Tensor = self.head(x)
        return out

    def loss(self, ids: Array, targets: Array) -> Tensor:
        """Mean next-token cross-entropy of ``targets`` ``(B, T)`` given ``ids`` ``(B, T)``.

        Parameters
        ----------
        ids : array_like of int
            Tokens, of shape ``(batch, time)``.
        targets : array_like of int
            The token that follows each of `ids`, of the same shape.

        Returns
        -------
        Tensor
            Mean cross-entropy in nats, a scalar.
        """
        logits = self(ids)
        return ops.cross_entropy(logits.reshape(-1, self.config.vocab), targets.reshape(-1))

    def generate(
        self,
        prompt: npt.ArrayLike,
        steps: int,
        temperature: float = 1.0,
        rng: np.random.Generator | None = None,
        use_cache: bool = True,
    ) -> Array:
        """Extend a ``prompt`` by ``steps`` sampled tokens; returns prompt and samples.

        A 1-D prompt gives a 1-D result; a ``(B, T)`` batch of equal-length prompts gives
        ``(B, T + steps)``, drawing one token per row from ``rng`` at each step.

        The model sees the last ``context`` tokens. With ``use_cache`` each step feeds
        one token through the :class:`~generativeaikit.neural.KVCache`; when the window is full the
        cache is rebuilt from the last ``context`` tokens, so both paths see the same
        window and agree. ``rng`` defaults to ``default_rng(DEFAULT_SEED)``.

        Parameters
        ----------
        prompt : array_like of int
            Tokens to continue, of shape ``(length,)`` or ``(batch, length)``.
        steps : int
            Number of tokens to generate.
        temperature : float, default 1.0
            Divides the logits; 0 always takes the most likely token.
        rng : numpy.random.Generator, optional
            Source of the random draws. The default is seeded with ``DEFAULT_SEED``.
        use_cache : bool, default True
            Reuse the keys and values of earlier tokens instead of recomputing them.

        Returns
        -------
        numpy.ndarray of int
            The prompt followed by the new tokens, of shape ``(length + steps,)`` or
            ``(batch, length + steps)``.
        """
        given = np.asarray(prompt)
        if given.ndim > 2:
            raise ValueError(f"prompt must be 1-D or (B, T), not {given.shape}")
        tokens = (given if given.ndim == 2 else given.reshape(1, -1)).astype(np.int64)
        if not tokens.size:
            raise ValueError("generate needs a non-empty prompt")
        _validation.integer(steps, "steps")
        gen = np.random.default_rng(DEFAULT_SEED) if rng is None else rng
        ctx = self.config.context
        cache: list[KVCache] | None = None
        with no_grad():
            for _ in range(steps):
                if not use_cache:
                    logits = self(tokens[:, -ctx:])
                elif cache is None or cache[0].length == ctx:
                    cache = self.new_cache()
                    logits = self(tokens[:, -ctx:], cache)
                else:
                    logits = self(tokens[:, -1:], cache)
                drawn = [[sample_logits(row, temperature, gen)] for row in logits.data[:, -1]]
                tokens = np.concatenate([tokens, drawn], axis=1)
        return tokens if given.ndim == 2 else tokens[0]


def _residual(name: str) -> bool:
    return name.endswith(("attn.proj.weight", "mlp.layers.1.weight"))
