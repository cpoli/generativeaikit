"""Weight tying: one matrix both reads words in and scores them on the way out.

A language model holds a word table :math:`E` at its input and another
:math:`V\\times d` matrix :math:`U` in front of its softmax. Tying sets

.. math::

   p(w\\mid h) = \\mathrm{softmax}(E h)_w,\\qquad U = E,

which removes :math:`Vd` parameters, most of a small word-level model, and lets
every word's input vector learn from each time the word is predicted or rejected
(Press and Wolf 2017, Inan et al. 2017).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["TyingRun", "train_language_model"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


@dataclass(frozen=True)
class TyingRun:
    """A small language model trained with or without tied embeddings.

    Parameters
    ----------
    tied
        Whether the output matrix is the input table.
    parameters
        Trainable parameters.
    steps
        Training steps at which ``val_loss`` was measured.
    val_loss
        Held-out cross-entropy at those steps, in nats per word.
    embedding
        The learned input table, shape ``(vocab_size, d_model)``.
    """

    tied: bool
    parameters: int
    steps: IntArray
    val_loss: FloatArray
    embedding: FloatArray


def train_language_model(
    train: ArrayLike,
    val: ArrayLike,
    vocab_size: int,
    tied: bool,
    d_model: int = 32,
    context: int = 16,
    steps: int = 400,
    batch: int = 16,
    lr: float = 3e-3,
    evaluations: int = 10,
    seed: int = DEFAULT_SEED,
) -> TyingRun:
    """Train a one-layer transformer language model, tied or untied, and track held-out loss.

    Parameters
    ----------
    train
        Training text as word ids.
    val
        Held-out text as word ids, at least ``context + 1`` long.
    vocab_size
        Number of words.
    tied
        Use the input table as the output matrix.
    d_model
        Model width, a multiple of 2.
    context
        Words per training window.
    steps
        Adam steps.
    batch
        Windows per step.
    lr
        Adam step size.
    evaluations
        Number of times the held-out loss is measured, evenly spaced.
    seed
        Seed of the initialization and the batches.

    Returns
    -------
    TyingRun
        The size, the held-out curve and the word vectors.

    References
    ----------
    O. Press and L. Wolf, "Using the output embedding to improve language
    models", *EACL 2017*, 157-163.

    Examples
    --------
    >>> text = [0, 1, 2, 3] * 20
    >>> tied = train_language_model(text, text, 4, True, steps=4, evaluations=2)
    >>> untied = train_language_model(text, text, 4, False, steps=4, evaluations=2)
    >>> untied.parameters - tied.parameters == 4 * 32
    True
    """
    _validation.integer(evaluations, "evaluations", minimum=1)
    _validation.integer(steps, "steps", minimum=evaluations)
    x, y = np.asarray(train, dtype=np.int64), np.asarray(val, dtype=np.int64)
    for a, name in ((x, "train"), (y, "val")):
        if len(a) <= context:
            raise ValueError(f"{name} must have more than {context} words, got {len(a)}")
    model = nn.TinyGPT(vocab_size, d_model, 1, 2, context, seed=seed, tie_weights=tied)
    opt = nn.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = (len(y) - 1) // context
    windows = np.arange(n)[:, None] * context + np.arange(context + 1)
    at = np.linspace(steps / evaluations, steps, evaluations).round().astype(np.int64)
    curve = []
    for t in range(1, steps + 1):
        i = rng.integers(len(x) - context, size=batch)
        b = x[i[:, None] + np.arange(context + 1)]
        opt.zero_grad()
        model.loss(b[:, :-1], b[:, 1:]).backward()
        opt.step()
        if t in at:
            with nn.no_grad():
                curve.append(float(model.loss(y[windows[:, :-1]], y[windows[:, 1:]]).data))
    return TyingRun(tied, model.num_parameters(), at, np.array(curve), model.tok.weight.data.copy())
