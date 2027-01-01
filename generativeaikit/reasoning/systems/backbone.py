"""A causal transformer over input vectors, shared by ICL, verifiers and Coconut.

:class:`~generativeaikit.neural.TinyGPT` reads token ids. Three reasoning models need to read
vectors instead: the in-context regression model reads ``(x, y)`` points, a verifier puts
a score head on top, and Coconut feeds hidden states back as inputs. :class:`Backbone`
is the part they share: learned positions, pre-LN blocks and a final layer norm.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["Backbone"]


class Backbone(neural.Module):
    """Causal pre-LN transformer from ``(B, T, d_model)`` inputs to hidden states.

    Parameters
    ----------
    d_model, n_layers, n_heads, context
        Width, depth, heads and the longest sequence.
    seed
        Seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural
    >>> net = Backbone(16, 1, 2, 8, seed=0)
    >>> net(neural.Tensor(np.zeros((2, 5, 16)))).shape
    (2, 5, 16)
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        n_heads: int,
        context: int,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(n_layers, "n_layers", 1)
        _validation.integer(context, "context", 1)
        rng = np.random.default_rng(seed)
        self.d_model = d_model
        self.context = context
        self.pos = neural.Embedding(context, d_model, rng=rng)
        self.blocks = [neural.TransformerBlock(d_model, n_heads, rng=rng) for _ in range(n_layers)]
        self.ln_f = neural.LayerNorm(d_model)

    def forward(self, x: neural.Tensor) -> neural.Tensor:
        """Hidden states ``(B, T, d_model)`` of the inputs ``x``.

        Parameters
        ----------
        x
            ``(B, T, d_model)`` input vectors, with ``T`` at most ``context``.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, T, d_model)`` hidden states after the final layer norm; position ``t``
            depends only on inputs up to ``t``.

        Raises
        ------
        ValueError
            ``x`` is longer than ``context``.
        """
        T = x.shape[1]
        if self.context < T:
            raise ValueError(f"{T} positions exceed the context {self.context}")
        h = x + self.pos(np.arange(T))
        for block in self.blocks:
            h = block(h)
        out: neural.Tensor = self.ln_f(h)
        return out
