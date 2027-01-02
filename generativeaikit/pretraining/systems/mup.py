"""Maximal-update parametrization (μP): hyperparameters that transfer across width."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import FloatArray, IntArray, MupSweep
from generativeaikit.pretraining.systems.optim import ScaledAdam

__all__ = ["CharMLP", "mup_sweep"]

Parametrization = Literal["sp", "mup"]


def _normal(std: float) -> Callable[[tuple[int, ...], np.random.Generator], FloatArray]:
    def init(shape: tuple[int, ...], rng: np.random.Generator) -> FloatArray:
        return rng.normal(0.0, std, size=shape)

    return init


def _zeros(shape: tuple[int, ...], rng: np.random.Generator) -> FloatArray:
    return np.zeros(shape)


class CharMLP(nn.Module):
    """A next-character MLP: embed ``context`` characters, two ReLU layers of ``width``.

    ``parametrization="sp"`` is the standard one: every matrix starts with standard
    deviation :math:`1/\\sqrt{\\text{fan-in}}` and every parameter shares Adam's
    learning rate. ``"mup"`` follows Yang et al. (2022, table 3) for Adam with width
    multiplier :math:`m = \\text{width}/\\text{base\\_width}`:

    * the hidden ``width x width`` matrix trains at ``lr / m``;
    * the readout starts at zero and its logits are multiplied by ``1 / m``;
    * input weights, biases and embeddings keep ``lr``.

    At ``width == base_width`` the two coincide except for the readout's
    initialization.

    Parameters
    ----------
    vocab
        Vocabulary size.
    context
        Number of characters read.
    embed
        Embedding dimension of each character.
    width
        Width of both hidden layers.
    parametrization
        ``"sp"`` (standard) or ``"mup"``.
    base_width
        Width at which the multiplier ``m`` is 1; used by ``"mup"`` only.
    seed
        Seed of the initial weights.

    References
    ----------
    G. Yang et al., "Tensor programs V: tuning large neural networks via zero-shot
    hyperparameter transfer", arXiv:2203.03466, 2022.

    Examples
    --------
    >>> m = generativeaikit.pretraining.CharMLP(10, 4, 3, 16, "mup", base_width=8, seed=0)
    >>> m(np.zeros((2, 4), dtype=int)).shape, float(abs(m.out.weight.data).max())
    ((2, 10), 0.0)
    """

    def __init__(
        self,
        vocab: int,
        context: int,
        embed: int,
        width: int,
        parametrization: Parametrization = "sp",
        base_width: int = 32,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        for value, name in [
            (vocab, "vocab"),
            (context, "context"),
            (embed, "embed"),
            (width, "width"),
            (base_width, "base_width"),
        ]:
            _validation.integer(value, name, minimum=1)
        if parametrization not in ("sp", "mup"):
            raise ValueError(f"parametrization must be 'sp' or 'mup', got {parametrization!r}")
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.parametrization, self.context = parametrization, context
        self.multiplier = width / base_width if parametrization == "mup" else 1.0
        self.emb = nn.Embedding(vocab, embed, rng=rng, std=1.0)
        fan = context * embed
        self.inp = nn.Linear(fan, width, rng=rng, init=_normal(fan**-0.5))
        self.hidden = nn.Linear(width, width, rng=rng, init=_normal(width**-0.5))
        readout = _zeros if parametrization == "mup" else _normal(width**-0.5)
        self.out = nn.Linear(width, vocab, rng=rng, init=readout)

    def forward(self, ids: IntArray) -> nn.Tensor:
        """Logits ``(B, vocab)`` for the character after ``ids`` ``(B, context)``.

        Parameters
        ----------
        ids
            ``(B, context)`` token ids.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, vocab)`` logits.
        """
        _validation.array(ids, "ids", shape=(None, self.context), kind="iu")
        x = self.emb(ids).reshape(ids.shape[0], -1)
        h = nn.relu(self.hidden(nn.relu(self.inp(x))))
        logits: nn.Tensor = self.out(h)
        return logits * (1.0 / self.multiplier)

    def optimizer(self, lr: float) -> ScaledAdam:
        """Adam with the per-parameter learning rates of the parametrization.

        Parameters
        ----------
        lr
            Base learning rate, before the per-parameter scales.

        Returns
        -------
        generativeaikit.pretraining.systems.optim.ScaledAdam
            The optimizer, without weight decay.
        """
        params = self.parameters()
        hidden = self.hidden.weight
        scales = [1.0 / self.multiplier if p is hidden else 1.0 for p in params]
        return ScaledAdam(params, scales, lr=lr)


def mup_sweep(
    ids: IntArray,
    vocab: int,
    widths: Sequence[int],
    lrs: Sequence[float],
    parametrization: Parametrization,
    steps: int = 200,
    batch: int = 32,
    context: int = 8,
    embed: int = 16,
    base_width: int = 32,
    seed: int = DEFAULT_SEED,
) -> MupSweep:
    """Train a :class:`CharMLP` for every ``(width, lr)`` and record its loss.

    The loss is the mean training loss over the last quarter of ``steps``; a run that
    diverges scores ``inf``. Every run sees the same batches. Under μP the best
    learning rate should stay put as width grows; under SP it drifts down.

    Parameters
    ----------
    ids
        1-D token ids of the training text, longer than ``context``.
    vocab
        Vocabulary size.
    widths
        Hidden widths to train.
    lrs
        Base learning rates to try at each width.
    parametrization
        ``"sp"`` or ``"mup"``, as for :class:`CharMLP`.
    steps
        Training steps per run.
    batch
        Windows per step.
    context
        Number of characters the model reads.
    embed
        Embedding dimension of each character.
    base_width
        Width at which μP and the standard parametrization use the same rates.
    seed
        Seed of the initial weights and of the batches.

    Returns
    -------
    generativeaikit.pretraining.core.base.MupSweep
        The loss of every run, widths along rows and learning rates along columns.

    Examples
    --------
    >>> ids = np.arange(400) % 7
    >>> s = generativeaikit.pretraining.mup_sweep(ids, 7, [8, 16], [1e-2, 1e-1], "mup", steps=8)
    >>> s.losses.shape, bool(np.isfinite(s.losses).all())
    ((2, 2), True)
    """
    _validation.array(ids, "ids", ndim=1, kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(ids) - context, size=(steps, batch))
    xs = ids[starts[..., None] + np.arange(context)]
    ys = ids[starts + context]
    losses = np.empty((len(widths), len(lrs)))
    tail = max(1, steps // 4)
    for i, width in enumerate(widths):
        for j, lr in enumerate(lrs):
            model = CharMLP(vocab, context, embed, width, parametrization, base_width, seed)
            opt = model.optimizer(lr)
            run = []
            for s in range(steps):
                opt.zero_grad()
                loss = nn.cross_entropy(model(xs[s]), ys[s])
                if not np.isfinite(loss.item()):
                    break
                loss.backward()
                opt.step()
                run.append(loss.item())
            losses[i, j] = np.mean(run[-tail:]) if len(run) == steps else np.inf
    return MupSweep(parametrization, np.asarray(widths), np.asarray(lrs, dtype=float), losses)
