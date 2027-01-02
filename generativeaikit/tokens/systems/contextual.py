"""Contextual word vectors: a word's vector depends on the sentence it is in (ELMo).

A static table gives *bank* one vector for the river and the money. ELMo
(Peters et al. 2018) trains two recurrent language models, one reading left to
right and one right to left, and describes the word at position :math:`t` by
their hidden states, mixed over layers :math:`j` with weights learned by each task:

.. math::

   \\mathrm{ELMo}_t = \\gamma\\sum_j s_j\\,
   [\\overrightarrow{h}_{t,j};\\overleftarrow{h}_{t,j}],
   \\qquad s = \\mathrm{softmax}(w).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["BiLM", "scalar_mix", "train_bilm"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


class _Direction(nn.Module):
    """One LSTM language model over a word table."""

    def __init__(self, vocab_size: int, dim: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, rng=rng)
        self.cell = nn.LSTMCell(dim, dim, rng=rng)
        self.out = nn.Linear(dim, vocab_size, rng=rng)

    def states(self, ids: IntArray) -> nn.Tensor:
        state = None
        hs = []
        for t in range(ids.shape[1]):
            state = self.cell(self.emb(ids[:, t]), state)
            hs.append(state[0])
        return nn.stack(hs, axis=1)


class BiLM(nn.Module):
    """A forward and a backward LSTM language model, trained jointly.

    The two directions share nothing, so neither ever sees the word it has to
    predict. ELMo shares the word table and output layer between directions, builds
    words from characters and stacks two LSTM layers; this version has one layer.

    Parameters
    ----------
    vocab_size
        Number of word ids.
    dim
        Width of the word table and of each LSTM.
    seed
        Initialization seed.

    Examples
    --------
    >>> BiLM(10, 4).layers(np.array([[1, 2, 3]])).shape
    (2, 1, 3, 8)
    """

    def __init__(self, vocab_size: int, dim: int = 16, seed: int = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(vocab_size, "vocab_size", minimum=1)
        _validation.integer(dim, "dim", minimum=1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.fwd = _Direction(vocab_size, dim, rng)
        self.bwd = _Direction(vocab_size, dim, rng)

    def loss(self, ids: IntArray) -> nn.Tensor:
        """Mean of the two next-word cross-entropies, one in each reading direction.

        Parameters
        ----------
        ids
            Sentences of equal length, shape ``(B, T)``.

        Returns
        -------
        generativeaikit.neural.Tensor
            Scalar loss in nats per word.
        """
        x = np.asarray(ids, dtype=np.int64)
        total = [
            nn.cross_entropy(lm.out(lm.states(s[:, :-1])), s[:, 1:])
            for lm, s in ((self.fwd, x), (self.bwd, x[:, ::-1]))
        ]
        return (total[0] + total[1]) * 0.5

    def layers(self, ids: IntArray) -> FloatArray:
        """The static layer and the contextual layer for every word.

        Parameters
        ----------
        ids
            Sentences of equal length, shape ``(B, T)``.

        Returns
        -------
        numpy.ndarray
            Shape ``(2, B, T, 2 * dim)``. Layer 0 is the word table, the same in every
            sentence; layer 1 joins the forward state, which has read the words up to ``t``,
            and the backward state, which has read the words from ``t`` on.
        """
        x = np.asarray(ids, dtype=np.int64)
        with nn.no_grad():
            static = [self.fwd.emb(x).data, self.bwd.emb(x).data]
            hidden = [self.fwd.states(x).data, self.bwd.states(x[:, ::-1]).data[:, ::-1]]
        out: FloatArray = np.stack([np.concatenate(p, axis=-1) for p in (static, hidden)])
        return out


def train_bilm(
    sentences: ArrayLike,
    vocab_size: int,
    dim: int = 16,
    steps: int = 300,
    batch: int = 32,
    lr: float = 0.01,
    seed: int = DEFAULT_SEED,
) -> tuple[BiLM, FloatArray]:
    """Train a :class:`BiLM` on unlabelled sentences of equal length.

    Parameters
    ----------
    sentences
        Word ids, shape ``(N, T)``.
    vocab_size
        Number of word ids.
    dim
        Width of each direction.
    steps
        Adam steps.
    batch
        Sentences per step.
    lr
        Adam step size.
    seed
        Seed of the initialization and the batches.

    Returns
    -------
    tuple
        The trained :class:`BiLM` and its loss at each step.

    References
    ----------
    M. E. Peters et al., "Deep contextualized word representations",
    *NAACL-HLT 2018*, 2227-2237.

    Examples
    --------
    >>> X = np.array([[0, 1, 2], [3, 1, 4]] * 8)
    >>> lm, losses = train_bilm(X, 5, dim=8, steps=60)
    >>> bool(losses[-1] < losses[0])
    True
    """
    X = np.asarray(sentences, dtype=np.int64)
    _validation.array(X, "sentences", ndim=2, kind="iu")
    model = BiLM(vocab_size, dim, seed)
    result = nn.train(
        model,
        lambda rng: X[rng.integers(len(X), size=batch)],
        lambda m, b: m.loss(b),  # type: ignore[attr-defined]
        nn.Adam(model.parameters(), lr=lr),
        steps,
        seed=seed,
    )
    return model, np.asarray(result.losses)


def scalar_mix(layers: FloatArray, weights: ArrayLike, gamma: float = 1.0) -> FloatArray:
    """ELMo's task-specific mixture of layers.

    Parameters
    ----------
    layers
        Shape ``(n_layers, ...)``, for example from :meth:`BiLM.layers`.
    weights
        One unnormalized weight per layer; a softmax turns them into proportions.
    gamma
        Overall scale.

    Returns
    -------
    numpy.ndarray
        Shape ``layers.shape[1:]``.

    Examples
    --------
    >>> scalar_mix(np.array([[0.0, 2.0], [4.0, 4.0]]), [0.0, 0.0]).tolist()
    [2.0, 3.0]
    """
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(layers),):
        raise ValueError(f"weights must have shape ({len(layers)},), got {w.shape}")
    s = np.exp(w - w.max())
    s = s / s.sum()
    out: FloatArray = gamma * np.tensordot(s, layers, axes=1)
    return out
