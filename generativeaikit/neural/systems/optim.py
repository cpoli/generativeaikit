"""Optimizers that update parameter tensors in place, and global-norm gradient clipping."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from generativeaikit import _validation
from generativeaikit.neural.core.tensor import Array, Tensor

__all__ = ["SGD", "Adam", "AdamW", "Optimizer", "clip_grad_norm"]


def _non_negative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    if not 0 <= value < float("inf"):
        raise ValueError(f"{name} must be non-negative and finite, got {value}")


class Optimizer:
    """The base class: holds the parameters and the learning rate ``lr``.

    ``step()`` updates every parameter that has a ``grad`` and skips the rest; the
    learning rate may be changed between steps (see :func:`~generativeaikit.neural.train`).

    Parameters
    ----------
    params : iterable of Tensor
        Parameters to update, for example ``model.parameters()``.
    lr : float
        Learning rate.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.SGD(nn.Linear(2, 1, rng=0).parameters(), lr=0.1).lr
    0.1
    """

    def __init__(self, params: Iterable[Tensor], lr: float) -> None:
        self.params = list(params)
        if not self.params:
            raise ValueError("the optimizer got no parameters")
        for p in self.params:
            if not isinstance(p, Tensor):
                raise TypeError("parameters must be Tensors")
        _validation.positive(lr, "lr")
        self.lr = float(lr)
        self.t = 0

    def zero_grad(self) -> None:
        """Clear the ``grad`` of every parameter."""
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        """Apply one update to every parameter with a gradient."""
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is not None:
                self._update(i, p, p.grad)

    def _update(self, i: int, p: Tensor, g: Array) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with heavy-ball momentum and L2 weight decay.

    ``v <- mu v + g``, ``p <- p - lr v`` with ``g = grad + wd p`` (the PyTorch form of
    Polyak momentum; ``mu = 0`` is plain SGD).

    Parameters
    ----------
    params : iterable of Tensor
        Parameters to update, for example ``model.parameters()``.
    lr : float, default 0.01
        Learning rate.
    momentum : float, default 0.0
        Fraction of the previous step kept in the velocity.
    weight_decay : float, default 0.0
        L2 penalty, added to the gradient.

    References
    ----------
    H. Robbins and S. Monro, "A stochastic approximation method", *Ann. Math. Stat.*,
    1951; B. T. Polyak, "Some methods of speeding up the convergence of iteration
    methods", *USSR Comput. Math. Math. Phys.*, 1964.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> p = nn.Tensor(np.array([1.0]), requires_grad=True)
    >>> p.grad = np.array([2.0])
    >>> nn.SGD([p], lr=0.1).step()
    >>> p.data
    array([0.8])
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        _validation.probability(momentum, "momentum")
        _non_negative(weight_decay, "weight_decay")
        self.momentum, self.weight_decay = float(momentum), float(weight_decay)
        self.velocity: list[Array | None] = [None] * len(self.params)

    def _update(self, i: int, p: Tensor, g: Array) -> None:
        if self.weight_decay:
            g = g + self.weight_decay * p.data
        if self.momentum:
            v = self.velocity[i]
            v = g.copy() if v is None else self.momentum * v + g
            self.velocity[i] = v
            g = v
        p.data -= self.lr * g


class Adam(Optimizer):
    """Adam: per-coordinate steps from bias-corrected first and second moments.

    ``m <- b1 m + (1-b1) g``, ``v <- b2 v + (1-b2) g^2``,
    ``p <- p - lr m_hat / (sqrt(v_hat) + eps)``. ``weight_decay`` adds ``wd p`` to the
    gradient (coupled L2); use :class:`AdamW` for decoupled decay.

    Parameters
    ----------
    params : iterable of Tensor
        Parameters to update, for example ``model.parameters()``.
    lr : float, default 1e-3
        Learning rate.
    betas : tuple of float, optional
        Decay rates of the running means of the gradient and of its square.
        Defaults to ``(0.9, 0.999)``.
    eps : float, default 1e-8
        Added to the denominator, to avoid a division by zero.
    weight_decay : float, default 0.0
        L2 penalty, added to the gradient.

    References
    ----------
    D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization", *ICLR*, 2015,
    algorithm 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> p = nn.Tensor(np.array([1.0]), requires_grad=True)
    >>> p.grad = np.array([5.0])
    >>> nn.Adam([p], lr=0.1).step()
    >>> bool(np.isclose(p.data[0], 0.9, rtol=1e-6))
    True
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        if len(betas) != 2:
            raise ValueError("betas must be a pair")
        for b in betas:
            _validation.probability(b, "beta")
            if b == 1:
                raise ValueError("beta must be below 1")
        _validation.positive(eps, "eps")
        _non_negative(weight_decay, "weight_decay")
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps, self.weight_decay = float(eps), float(weight_decay)
        self.m: list[Array] = [np.zeros_like(p.data) for p in self.params]
        self.v: list[Array] = [np.zeros_like(p.data) for p in self.params]
        self.steps = [0] * len(self.params)

    def _decay(self, p: Tensor, g: Array) -> Array:
        return g + self.weight_decay * p.data if self.weight_decay else g

    def _update(self, i: int, p: Tensor, g: Array) -> None:
        g = self._decay(p, g)
        b1, b2 = self.betas
        self.steps[i] += 1
        n = self.steps[i]
        m, v = self.m[i], self.v[i]
        m *= b1
        m += (1 - b1) * g
        v *= b2
        v += (1 - b2) * g * g
        step = (self.lr / (1 - b1**n)) * m / (np.sqrt(v / (1 - b2**n)) + self.eps)
        p.data -= step


class AdamW(Adam):
    """Adam with decoupled weight decay: ``p <- p - lr wd p`` beside the Adam step.

    Parameters
    ----------
    params : iterable of Tensor
        Parameters to update, for example ``model.parameters()``.
    lr : float, default 1e-3
        Learning rate.
    betas : tuple of float, optional
        Decay rates of the running means of the gradient and of its square.
        Defaults to ``(0.9, 0.999)``.
    eps : float, default 1e-8
        Added to the denominator, to avoid a division by zero.
    weight_decay : float, default 0.01
        Decoupled decay: each step shrinks the weights by ``lr * weight_decay``.

    References
    ----------
    I. Loshchilov and F. Hutter, "Decoupled weight decay regularization", *ICLR*, 2019,
    algorithm 2.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> p = nn.Tensor(np.array([1.0]), requires_grad=True)
    >>> p.grad = np.array([0.0])
    >>> nn.AdamW([p], lr=0.1, weight_decay=0.5).step()
    >>> p.data
    array([0.95])
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(params, lr, betas, eps, weight_decay)

    def _decay(self, p: Tensor, g: Array) -> Array:
        if self.weight_decay:
            p.data -= self.lr * self.weight_decay * p.data
        return g


def clip_grad_norm(params: Iterable[Tensor], max_norm: float) -> float:
    """Scale all gradients together so their global L2 norm is at most ``max_norm``.

    Parameters without a gradient are ignored.

    Parameters
    ----------
    params : iterable of Tensor
        Parameters whose gradients are scaled in place, for example ``model.parameters()``.
    max_norm : float
        Largest global norm allowed.

    Returns
    -------
    float
        The norm before clipping.

    References
    ----------
    R. Pascanu, T. Mikolov and Y. Bengio, "On the difficulty of training recurrent neural
    networks", *ICML*, 2013, algorithm 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> p = nn.Tensor(np.zeros(2), requires_grad=True)
    >>> p.grad = np.array([3.0, 4.0])
    >>> nn.clip_grad_norm([p], 1.0), p.grad
    (5.0, array([0.6, 0.8]))
    """
    _validation.positive(max_norm, "max_norm")
    grads = [p.grad for p in params if p.grad is not None]
    norm = float(np.sqrt(sum(float(np.vdot(g, g)) for g in grads)))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for g in grads:
            g *= scale
    return norm
