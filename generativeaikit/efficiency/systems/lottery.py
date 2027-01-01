"""Iterative magnitude pruning with rewinding: the lottery ticket hypothesis."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.efficiency.core.base import LotteryTicket
from generativeaikit.efficiency.utils.modules import get_submodule, linear_layers

__all__ = ["MaskedOptimizer", "apply_masks", "find_ticket", "magnitude_masks"]

Array = npt.NDArray[Any]
Masks = Mapping[str, Array]


def _weight(model: nn.Module, name: str) -> nn.Tensor:
    layer = get_submodule(model, name)
    if not isinstance(layer, nn.Linear):
        raise TypeError(f"{name!r} is a {type(layer).__name__}, not a Linear")
    return layer.weight


def magnitude_masks(
    model: nn.Module,
    sparsity: float,
    masks: Masks | None = None,
    layers: Sequence[str] | None = None,
) -> dict[str, Array]:
    """Layer-wise keep-masks that remove a fraction ``sparsity`` of the surviving weights.

    In each layer the smallest-magnitude weights still kept by ``masks`` are removed, so
    ``r`` rounds at rate ``p`` keep ``(1 - p)^r`` of the weights (up to rounding).

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The trained model whose magnitudes decide.
    sparsity : float
        Fraction of the surviving weights to remove in this round, in ``[0, 1]``.
    masks : mapping of str to numpy.ndarray, optional
        Current masks; by default every weight survives.
    layers : sequence of str, optional
        Layers to prune; by default the keys of ``masks``, or every
        :class:`~generativeaikit.neural.Linear`.

    Returns
    -------
    dict of str to numpy.ndarray
        Layer name to its new boolean keep-mask, the shape of the layer's weight.

    References
    ----------
    Han, Pool, Tran and Dally, *Learning both Weights and Connections for Efficient
    Neural Networks*, NeurIPS 2015; Frankle and Carbin, *The Lottery Ticket Hypothesis*,
    ICLR 2019, Algorithm (iterative pruning).

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> mlp = nn.MLP([4, 10, 2], rng=0)
    >>> m = ef.magnitude_masks(mlp, 0.5)
    >>> int(m["layers.0"].sum()), int(ef.magnitude_masks(mlp, 0.5, m)["layers.0"].sum())
    (20, 10)
    """
    _validation.probability(sparsity, "sparsity")
    if layers is None:
        layers = list(masks) if masks else [n for n, _ in linear_layers(model)]
    out: dict[str, Array] = {}
    for name in layers:
        W = _weight(model, name).data
        keep = np.ones(W.shape, bool) if masks is None or name not in masks else masks[name]
        alive = np.flatnonzero(keep)
        drop = int(round(sparsity * alive.size))
        order = alive[np.argsort(np.abs(W.ravel()[alive]), kind="stable")]
        new = keep.copy().ravel()
        new[order[:drop]] = False
        out[name] = new.reshape(W.shape)
    return out


def apply_masks(model: nn.Module, masks: Masks) -> None:
    """Zero, in place, the weights that ``masks`` removes.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The model to prune; its layer weights are modified.
    masks : mapping of str to numpy.ndarray
        Dotted layer name to a boolean keep-mask, the shape of the layer's weight. Layers
        without a mask are left alone.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> mlp = nn.MLP([2, 2], rng=0)
    >>> ef.apply_masks(mlp, {"layers.0": np.eye(2, dtype=bool)})
    >>> int(np.count_nonzero(mlp.layers[0].weight.data))
    2
    """
    for name, keep in masks.items():
        W = _weight(model, name)
        W.data = np.where(keep, W.data, 0.0)


class MaskedOptimizer(nn.Optimizer):
    """Wrap an optimizer so that pruned weights stay at zero after every step.

    The gradient of a pruned weight is zeroed before the inner step (so momentum never
    builds up there) and the weight is zeroed again after it (so weight decay or Adam's
    bias cannot revive it). Works with :func:`generativeaikit.neural.train`, which sets ``lr``.

    Parameters
    ----------
    inner : generativeaikit.neural.Optimizer
        The optimizer to wrap; it must hold the masked weights.
    model : generativeaikit.neural.Module
        The model that ``masks`` names layers of.
    masks : mapping of str to numpy.ndarray
        Boolean keep-masks of layer weights.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> mlp = nn.MLP([2, 2], rng=0)
    >>> opt = ef.MaskedOptimizer(nn.SGD(mlp.parameters(), 0.1), mlp, {"layers.0": np.eye(2) > 0})
    >>> mlp(nn.Tensor(np.ones((1, 2)))).sum().backward()
    >>> opt.step()
    >>> int(np.count_nonzero(mlp.layers[0].weight.data))
    2
    """

    def __init__(self, inner: nn.Optimizer, model: nn.Module, masks: Masks) -> None:
        super().__init__(inner.params, inner.lr)
        self.inner = inner
        self.masked = [
            (_weight(model, name), np.asarray(keep, bool)) for name, keep in masks.items()
        ]
        ids = {id(p) for p in inner.params}
        if any(id(W) not in ids for W, _ in self.masked):
            raise ValueError("the inner optimizer does not hold every masked weight")
        for W, keep in self.masked:
            W.data = np.where(keep, W.data, 0.0)

    def step(self) -> None:
        """Update the surviving weights and leave the pruned ones at zero.

        Masks the gradients, steps the inner optimizer at the current ``lr``, then zeroes the
        pruned weights again.
        """
        self.t += 1
        self.inner.lr = self.lr
        for W, keep in self.masked:
            if W.grad is not None:
                W.grad = np.where(keep, W.grad, 0.0)
        self.inner.step()
        for W, keep in self.masked:
            W.data = np.where(keep, W.data, 0.0)


def find_ticket(
    model: nn.Module,
    train: Callable[[nn.Module, dict[str, Array]], float],
    rounds: int,
    rate: float = 0.2,
    layers: Sequence[str] | None = None,
) -> LotteryTicket:
    """Iterative magnitude pruning with rewinding to the initialization.

    Round ``r``: reset ``model`` to its initial weights, zero the pruned ones, call
    ``train(model, masks)`` (which must keep the pruned weights at zero, e.g. with
    :class:`MaskedOptimizer`) and record its score; then prune a fraction ``rate`` of the
    surviving weights by their *trained* magnitude.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The untrained network; it is trained in place and left in its last state.
    train : callable
        ``train(model, masks) -> score``, e.g. the test accuracy.
    rounds : int
        Pruning rounds after the dense run; density ends at about ``(1 - rate)^rounds``.
    rate : float
        Fraction of the surviving weights removed per round.
    layers : sequence of str, optional
        Layers to prune; by default every :class:`~generativeaikit.neural.Linear`.

    Returns
    -------
    LotteryTicket

    References
    ----------
    Frankle and Carbin, *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural
    Networks*, ICLR 2019, Section 2.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> t = ef.find_ticket(nn.MLP([4, 10, 2], rng=0), lambda m, k: 0.0, rounds=2, rate=0.5)
    >>> t.density.tolist()
    [1.0, 0.5, 0.25]
    """
    _validation.integer(rounds, "rounds")
    _validation.probability(rate, "rate")
    init = model.state_dict()
    names = [n for n, _ in linear_layers(model)] if layers is None else list(layers)
    masks = {name: np.ones(_weight(model, name).shape, bool) for name in names}
    density, scores = [], []
    for r in range(rounds + 1):
        model.load_state_dict(init)
        apply_masks(model, masks)
        scores.append(float(train(model, masks)))
        density.append(
            sum(int(m.sum()) for m in masks.values()) / sum(m.size for m in masks.values())
        )
        if r < rounds:
            masks = magnitude_masks(model, rate, masks)
    return LotteryTicket(masks=masks, density=np.array(density), scores=np.array(scores), init=init)
