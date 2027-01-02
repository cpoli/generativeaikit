"""Optimizers for pretraining: Muon, per-parameter learning rates and optimizer groups."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.pretraining.core.base import FloatArray

__all__ = [
    "LAMB",
    "LARS",
    "NS_COEFFICIENTS",
    "Muon",
    "OptimizerGroup",
    "ScaledAdam",
    "muon_param_groups",
    "newton_schulz",
]

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
"""Jordan et al.'s quintic Newton-Schulz coefficients ``(a, b, c)``."""


def newton_schulz(
    G: FloatArray, steps: int = 5, coefficients: Sequence[float] = NS_COEFFICIENTS
) -> FloatArray:
    """Approximate the orthogonal factor :math:`UV^\\top` of ``G = U S V^T``.

    After scaling ``X = G / ||G||_F`` (so every singular value is at most 1), iterate the
    odd polynomial

    .. math::

       X \\leftarrow aX + b(XX^\\top)X + c(XX^\\top)^2 X,

    which pushes each singular value towards 1 and leaves the singular vectors alone.
    ``(1.5, -0.5, 0)`` is the classical cubic iteration, which converges to
    :math:`UV^\\top`; the default quintic converges faster but only to singular values
    in roughly ``[0.7, 1.2]``.

    Parameters
    ----------
    G
        ``(rows, cols)`` matrix.
    steps
        Number of iterations.
    coefficients
        The three polynomial coefficients ``(a, b, c)``.

    Returns
    -------
    numpy.ndarray
        ``(rows, cols)`` approximation of the orthogonal factor.

    Raises
    ------
    ValueError
        ``G`` is not a finite matrix, or there are not three coefficients.

    References
    ----------
    K. Jordan et al., "Muon: an optimizer for hidden layers in neural networks", 2024,
    https://kellerjordan.github.io/posts/muon/; N. J. Higham, *Functions of matrices*,
    SIAM, 2008, sec. 8.3.

    Examples
    --------
    >>> G = np.random.default_rng(0).normal(size=(4, 3))
    >>> s = np.linalg.svd(generativeaikit.pretraining.newton_schulz(G), compute_uv=False)
    >>> bool(np.all((0.6 < s) & (s < 1.3)))
    True
    """
    _validation.array(G, "G", ndim=2, kind="f")
    _validation.integer(steps, "steps")
    if len(coefficients) != 3:
        raise ValueError("coefficients must be (a, b, c)")
    a, b, c = coefficients
    tall = G.shape[0] > G.shape[1]
    X = G.T if tall else G
    X = X / (np.linalg.norm(X) + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return np.asarray(X.T if tall else X)


class Muon(nn.Optimizer):
    """Momentum, then orthogonalize the update of each weight matrix.

    ``m <- mu m + g``; with Nesterov the update direction is ``g + mu m``; then
    ``p <- p - lr * sqrt(max(1, rows / cols)) * newton_schulz(direction)``. Only for
    2-D hidden weights: train embeddings, heads, gains and biases with AdamW (see
    :func:`muon_param_groups` and :class:`OptimizerGroup`).

    Parameters
    ----------
    params
        The weight matrices to train.
    lr
        Learning rate.
    momentum
        Momentum ``mu``.
    nesterov
        Use the Nesterov direction ``g + mu m`` rather than ``m``.
    ns_steps, coefficients
        Passed to :func:`newton_schulz`.

    References
    ----------
    K. Jordan et al., "Muon: an optimizer for hidden layers in neural networks", 2024;
    J. Liu et al., "Muon is scalable for LLM training", arXiv:2502.16982, 2025.

    Raises
    ------
    ValueError
        A parameter is not a matrix.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> p = nn.Tensor(np.eye(2), requires_grad=True)
    >>> p.grad = np.array([[1.0, 0.0], [0.0, 1e-3]])
    >>> opt = generativeaikit.pretraining.Muon([p], 0.1, ns_steps=20, coefficients=(1.5, -0.5, 0))
    >>> opt.step()
    >>> np.round(np.eye(2) - p.data, 3).tolist()
    [[0.1, 0.0], [0.0, 0.1]]
    """

    def __init__(
        self,
        params: Iterable[nn.Tensor],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        coefficients: Sequence[float] = NS_COEFFICIENTS,
    ) -> None:
        super().__init__(params, lr)
        for p in self.params:
            if p.ndim != 2:
                raise ValueError(f"Muon updates matrices only, got shape {p.shape}")
        _validation.probability(momentum, "momentum")
        _validation.integer(ns_steps, "ns_steps")
        self.momentum, self.nesterov = float(momentum), nesterov
        self.ns_steps, self.coefficients = ns_steps, tuple(coefficients)
        self.buffers = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i: int, p: nn.Tensor, g: FloatArray) -> None:
        m = self.buffers[i]
        m *= self.momentum
        m += g
        d = g + self.momentum * m if self.nesterov else m
        rows, cols = p.shape
        step = newton_schulz(d, self.ns_steps, self.coefficients)
        p.data -= self.lr * max(1.0, rows / cols) ** 0.5 * step


class ScaledAdam(nn.AdamW):
    """AdamW whose parameter ``i`` uses the learning rate ``lr * scales[i]``.

    The hook μP needs: hidden matrices get ``lr / width_multiplier`` (Yang et al. 2022,
    table 3).

    Parameters
    ----------
    params
        The parameters to train.
    scales
        One positive learning-rate multiplier per parameter.
    lr
        Base learning rate.
    betas
        Decay rates of the first and second moment averages.
    eps
        Term added to the denominator for stability.
    weight_decay
        Decoupled weight decay; it uses the scaled learning rate too.

    Raises
    ------
    ValueError
        There is not one scale per parameter, or a scale is not positive.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> ps = [nn.Tensor(np.ones(1), requires_grad=True) for _ in range(2)]
    >>> for p in ps:
    ...     p.grad = np.ones(1)
    >>> generativeaikit.pretraining.ScaledAdam(ps, [1.0, 0.5], lr=0.1, weight_decay=0).step()
    >>> [round(float(p.data[0]), 6) for p in ps]
    [0.9, 0.95]
    """

    def __init__(
        self,
        params: Iterable[nn.Tensor],
        scales: Sequence[float],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr, betas, eps, weight_decay)
        if len(scales) != len(self.params):
            raise ValueError(f"{len(scales)} scales for {len(self.params)} parameters")
        for s in scales:
            _validation.positive(s, "scale")
        self.scales = [float(s) for s in scales]

    def _update(self, i: int, p: nn.Tensor, g: FloatArray) -> None:
        base = self.lr
        self.lr = base * self.scales[i]
        try:
            super()._update(i, p, g)
        finally:
            self.lr = base


def _trust_ratio(p: FloatArray, update: FloatArray) -> float:
    """``|p| / |update|``, or 1 when either norm is zero."""
    a, b = float(np.linalg.norm(p)), float(np.linalg.norm(update))
    return a / b if a > 0 and b > 0 else 1.0


class LARS(nn.Optimizer):
    r"""Momentum SGD whose step in each layer is a fixed fraction of that layer's weights.

    .. math::
        v &\leftarrow \mu v + \eta\,\kappa\,\frac{\lVert w\rVert}{\lVert g\rVert
        + \lambda\lVert w\rVert}\,(g + \lambda w), \\
        w &\leftarrow w - v

    With one learning rate for every layer, the layer with the largest ratio of gradient to
    weight sets the highest rate that is stable. LARS removes that ratio, so the rate can
    grow with the batch. Each parameter tensor counts as one layer.

    Parameters
    ----------
    params
        The parameters to train.
    lr
        Global learning rate :math:`\eta`.
    momentum
        Momentum :math:`\mu`, in ``[0, 1)``.
    weight_decay
        Weight decay :math:`\lambda`, added to the gradient.
    trust
        Trust coefficient :math:`\kappa`: how much of its norm a layer may change in one
        step at ``lr = 1``, before momentum.

    Notes
    -----
    A tensor whose weights or gradient are all zero takes the ratio of norms as 1.

    References
    ----------
    Y. You, I. Gitman, B. Ginsburg, "Large batch training of convolutional networks",
    arXiv:1708.03888, 2017, algorithm 1.

    Examples
    --------
    The step does not depend on the size of the gradient:

    >>> from generativeaikit import neural as nn
    >>> for size in (1.0, 1000.0):
    ...     p = nn.Tensor(np.array([3.0, 4.0]), requires_grad=True)
    ...     p.grad = size * np.array([0.0, 1.0])
    ...     generativeaikit.pretraining.LARS([p], lr=1.0, trust=0.01).step()
    ...     print(p.data.round(6))
    [3.   3.95]
    [3.   3.95]
    """

    def __init__(
        self,
        params: Iterable[nn.Tensor],
        lr: float = 1.0,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        trust: float = 0.001,
    ) -> None:
        super().__init__(params, lr)
        _validation.positive(trust, "trust")
        if not 0 <= momentum < 1:
            raise ValueError(f"momentum must be in [0, 1), not {momentum}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be nonnegative, not {weight_decay}")
        self.momentum, self.weight_decay, self.trust = momentum, weight_decay, trust
        self._v: list[FloatArray] = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i: int, p: nn.Tensor, g: FloatArray) -> None:
        w, g_norm = float(np.linalg.norm(p.data)), float(np.linalg.norm(g))
        ratio = w / (g_norm + self.weight_decay * w) if w > 0 and g_norm > 0 else 1.0
        step = self.lr * self.trust * ratio * (g + self.weight_decay * p.data)
        self._v[i] = self.momentum * self._v[i] + step
        p.data = p.data - self._v[i]


class LAMB(nn.Optimizer):
    r"""Adam with LARS's layer-wise scaling: each layer moves by ``lr`` times its norm.

    .. math:: r = \frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda w, \qquad
        w \leftarrow w - \eta\,\frac{\lVert w\rVert}{\lVert r\rVert}\,r

    Each parameter tensor counts as one layer.

    Parameters
    ----------
    params
        The parameters to train.
    lr
        Learning rate :math:`\eta`: the relative change of each layer in one step.
    betas
        Decay rates of the first and second moment averages.
    eps
        Term :math:`\epsilon` added to the denominator for stability.
    weight_decay
        Weight decay :math:`\lambda`, part of the direction that is rescaled.

    Notes
    -----
    A tensor whose weights or direction are all zero takes the ratio of norms as 1.

    References
    ----------
    Y. You et al., "Large batch optimization for deep learning: training BERT in 76
    minutes", *ICLR*, 2020, algorithm 2.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> p = nn.Tensor(np.array([3.0, 4.0]), requires_grad=True)
    >>> p.grad = np.array([0.5, -2.0])
    >>> generativeaikit.pretraining.LAMB([p], lr=0.1, weight_decay=0.0).step()
    >>> round(float(np.linalg.norm(p.data - [3.0, 4.0])), 6)
    0.5
    """

    def __init__(
        self,
        params: Iterable[nn.Tensor],
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(params, lr)
        _validation.positive(eps, "eps")
        if not all(0 <= b < 1 for b in betas):
            raise ValueError(f"betas must be in [0, 1), not {betas}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be nonnegative, not {weight_decay}")
        self.betas, self.eps, self.weight_decay = betas, eps, weight_decay
        self._m: list[FloatArray] = [np.zeros_like(p.data) for p in self.params]
        self._v: list[FloatArray] = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i: int, p: nn.Tensor, g: FloatArray) -> None:
        b1, b2 = self.betas
        self._m[i] = b1 * self._m[i] + (1 - b1) * g
        self._v[i] = b2 * self._v[i] + (1 - b2) * g * g
        m, v = self._m[i] / (1 - b1**self.t), self._v[i] / (1 - b2**self.t)
        r = m / (np.sqrt(v) + self.eps) + self.weight_decay * p.data
        p.data = p.data - self.lr * _trust_ratio(p.data, r) * r


class OptimizerGroup(nn.Optimizer):
    """Several optimizers stepped together, with learning rates in fixed ratios.

    Setting ``lr`` (as :func:`generativeaikit.neural.train` does each step from a schedule) sets
    optimizer ``i`` to ``lr * ratios[i]``; ULMFiT's discriminative fine-tuning is
    ``ratios = 2.6 ** -(depth)``.

    Parameters
    ----------
    optimizers
        The optimizers to step together. Their learning rates are overwritten: the base rate
        starts at ``optimizers[0].lr / ratios[0]``.
    ratios
        One learning-rate multiplier per optimizer.

    Raises
    ------
    ValueError
        There are no optimizers, or not one ratio for each.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> a, b = nn.Linear(2, 2, rng=0), nn.Linear(2, 1, rng=1)
    >>> g = generativeaikit.pretraining.OptimizerGroup(
    ...     [nn.SGD(a.parameters(), lr=1.0), nn.SGD(b.parameters(), lr=1.0)], [1.0, 0.25])
    >>> g.lr = 0.4
    >>> [o.lr for o in g.optimizers]
    [0.4, 0.1]
    """

    def __init__(self, optimizers: Sequence[nn.Optimizer], ratios: Sequence[float]) -> None:
        if not optimizers or len(optimizers) != len(ratios):
            raise ValueError("need one ratio per optimizer, and at least one optimizer")
        for r in ratios:
            _validation.positive(r, "ratio")
        self.optimizers, self.ratios = list(optimizers), [float(r) for r in ratios]
        super().__init__([p for o in self.optimizers for p in o.params], optimizers[0].lr)
        self.lr = self.optimizers[0].lr / self.ratios[0]

    @property
    def lr(self) -> float:
        """The base learning rate. Setting it gives optimizer ``i`` the rate ``lr * ratios[i]``."""
        return self._lr

    @lr.setter
    def lr(self, value: float) -> None:
        self._lr = float(value)
        for o, r in zip(getattr(self, "optimizers", []), getattr(self, "ratios", []), strict=True):
            o.lr = self._lr * r

    def step(self) -> None:
        """Take one step with every optimizer, each at its own learning rate."""
        self.t += 1
        for o in self.optimizers:
            o.step()


def muon_param_groups(model: nn.Module) -> tuple[list[nn.Tensor], list[nn.Tensor]]:
    """Split a model's parameters into Muon's hidden matrices and the rest.

    Embeddings (``tok.``, ``pos.``) and output heads (``head``) stay with AdamW, as do
    all vectors, following Jordan et al. (2024).

    Parameters
    ----------
    model
        A model whose parameter names start with ``tok.``, ``pos.`` and ``head`` for the
        embeddings and heads, such as :class:`TinyTransformer`. Under any other name, such
        as the ``trunk.tok.`` of a :class:`Classifier`, a matrix counts as hidden.

    Returns
    -------
    tuple of list
        The hidden matrices, for :class:`Muon`, and all other parameters, for AdamW.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> hidden, other = pt.muon_param_groups(pt.TinyTransformer(5, 8, 1, 2, 4, seed=0))
    >>> len(hidden), len(other)
    (4, 13)
    """
    hidden: list[nn.Tensor] = []
    other: list[nn.Tensor] = []
    for name, p in model.named_parameters():
        matrix = p.ndim == 2 and not name.startswith(("tok.", "pos.", "head"))
        (hidden if matrix else other).append(p)
    return hidden, other
