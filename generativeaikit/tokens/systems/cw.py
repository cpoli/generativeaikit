"""Collobert and Weston (2008): word embeddings learned by ranking real windows above fakes.

A window of :math:`n` words is embedded, concatenated and scored by a small
network :math:`s(x) = w_2^\\top \\tanh(W_1 x + b_1)`. Replacing the centre
word by a random word gives a corrupted window :math:`\\tilde x`, and the
model learns to rank the real one higher by a margin,

.. math::

   \\ell = \\max\\bigl(0,\\ 1 - s(x) + s(\\tilde x)\\bigr).

No probabilities are normalised, so training costs nothing per vocabulary
word; the lookup table learned this way was the first neural embedding
reused across tasks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.tokens.core.base import Embeddings, Vocab

__all__ = ["WindowScorer", "cw_loss", "train_cw"]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = IntArray = np.ndarray


@dataclass(frozen=True)
class WindowScorer:
    """Parameters of the window scorer.

    Attributes
    ----------
    E
        Embedding table ``(V, d)``.
    W1
        Hidden weights ``(h, n * d)``.
    b1
        Hidden bias ``(h,)``.
    w2
        Output weights ``(h,)``.
    """

    E: FloatArray
    W1: FloatArray
    b1: FloatArray
    w2: FloatArray

    def score(self, windows: IntArray) -> FloatArray:
        """Score windows of words.

        Parameters
        ----------
        windows
            Word ids, shape ``(B, n)``: one window of ``n`` words per row.

        Returns
        -------
        numpy.ndarray
            Shape ``(B,)``, one unnormalised score per window; higher means more plausible.
        """
        x = self.E[windows].reshape(len(windows), -1)
        return np.asarray(np.tanh(x @ self.W1.T + self.b1) @ self.w2)


def cw_loss(
    model: WindowScorer, windows: IntArray, corrupt: IntArray
) -> tuple[float, WindowScorer]:
    """Mean hinge ranking loss of real versus corrupted windows, and its gradient.

    Back-propagation by hand: with :math:`a = \\tanh(W_1 x + b_1)` and
    :math:`\\delta = \\partial\\ell/\\partial s` (``-1`` for the real window,
    ``+1`` for the fake, 0 where the margin is met),
    :math:`\\nabla_{w_2} = \\delta a`,
    :math:`\\nabla_{z} = \\delta w_2 (1 - a^2)`,
    :math:`\\nabla_{W_1} = \\nabla_z x^\\top` and
    :math:`\\nabla_x = W_1^\\top \\nabla_z`, scattered back to the table.

    Parameters
    ----------
    model
        The scorer's parameters.
    windows
        Word ids of the real windows, shape ``(B, n)``.
    corrupt
        The same windows with the centre word replaced, shape ``(B, n)``.

    Returns
    -------
    tuple
        The loss and a :class:`WindowScorer` holding the gradients.

    Examples
    --------
    >>> z = WindowScorer(np.zeros((3, 1)), np.zeros((1, 2)), np.zeros(1), np.zeros(1))
    >>> loss, grad = cw_loss(z, np.array([[0, 1]]), np.array([[0, 2]]))
    >>> loss
    1.0
    """
    B, n = windows.shape
    both = np.concatenate([windows, corrupt])
    x = model.E[both].reshape(2 * B, -1)
    a = np.tanh(x @ model.W1.T + model.b1)
    s = a @ model.w2
    margin = 1.0 - s[:B] + s[B:]
    active = (margin > 0).astype(float) / B
    delta = np.concatenate([-active, active])
    dz = delta[:, None] * model.w2 * (1.0 - a * a)
    dx = (dz @ model.W1).reshape(2 * B, n, -1)
    dE = np.zeros_like(model.E)
    np.add.at(dE, both, dx)
    grad = WindowScorer(dE, dz.T @ x, dz.sum(axis=0), delta @ a)
    return float(np.maximum(margin, 0.0).mean()), grad


def train_cw(
    tokens: Sequence[str],
    vocab: Vocab,
    dim: int = 24,
    width: int = 5,
    hidden: int = 32,
    steps: int = 1500,
    batch: int = 128,
    lr: float = 0.1,
    seed: int = DEFAULT_SEED,
) -> Embeddings:
    """Train a Collobert-Weston window ranker with SGD and return its lookup table.

    Parameters
    ----------
    tokens
        Training words; out-of-vocabulary tokens are dropped.
    vocab
        The words to embed.
    dim
        Embedding dimension.
    width
        Window length ``n`` (odd); the centre word is corrupted.
    hidden
        Hidden units.
    steps
        SGD steps.
    batch
        Windows per step.
    lr
        Learning rate.
    seed
        Seed of initialisation, sampling and corruption.

    Returns
    -------
    generativeaikit.tokens.core.base.Embeddings
        The table ``E`` with the loss of every step.

    References
    ----------
    R. Collobert and J. Weston, "A unified architecture for natural language
    processing: deep neural networks with multitask learning", *ICML* 2008,
    160-167.

    Examples
    --------
    >>> from generativeaikit.tokens import build_vocab
    >>> toks = "the cat sat on the mat".split() * 40
    >>> e = train_cw(toks, build_vocab(toks), dim=4, width=3, hidden=8, steps=200, batch=16)
    >>> bool(e.losses[-20:].mean() < e.losses[:20].mean())
    True
    """
    _validation.integer(width, "width", minimum=1)
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    _validation.positive(lr, "lr")
    _validation.seed(seed)
    if width % 2 == 0:
        raise ValueError("width must be odd so that the window has a centre")
    ids = vocab.encode(tokens)
    if len(ids) < width:
        raise ValueError("need at least one full window of in-vocabulary tokens")
    rng = np.random.default_rng(seed)
    V = len(vocab)
    model = WindowScorer(
        rng.normal(0.0, 0.1, (V, dim)),
        rng.normal(0.0, 1.0 / np.sqrt(width * dim), (hidden, width * dim)),
        np.zeros(hidden),
        rng.normal(0.0, 1.0 / np.sqrt(hidden), hidden),
    )
    offsets = np.arange(width)
    losses = []
    for _ in range(steps):
        starts = rng.integers(0, len(ids) - width + 1, batch)
        windows = ids[starts[:, None] + offsets]
        corrupt = windows.copy()
        corrupt[:, width // 2] = rng.integers(0, V, batch)
        loss, g = cw_loss(model, windows, corrupt)
        losses.append(loss)
        for p, dp in zip(
            (model.E, model.W1, model.b1, model.w2), (g.E, g.W1, g.b1, g.w2), strict=True
        ):
            p -= lr * dp
    return Embeddings(vocab.words, model.E, np.array(losses))
