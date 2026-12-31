"""Optimizers on the road from SGD to Adam: Nesterov momentum, AdaGrad and RMSProp."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from generativeaikit import _validation
from generativeaikit.neural.core.tensor import Array, Tensor
from generativeaikit.neural.systems.optim import Optimizer

__all__ = ["AdaGrad", "Nesterov", "RMSProp"]


class Nesterov(Optimizer):
    """Nesterov's accelerated gradient: momentum with the gradient taken ahead.

    ``v <- mu v + g``, ``p <- p - lr (g + mu v)``. The parameters hold the look-ahead
    point ``x - lr mu v``, where the gradient is evaluated, and not the iterate ``x``
    itself; the two meet as the velocity ``v`` vanishes.

    Parameters
    ----------
    params : iterable of Tensor
        Parameters to update, for example ``model.parameters()``.
    lr : float, default 0.01
        Learning rate.
    momentum : float, default 0.9
        Fraction ``mu`` of the previous velocity kept.

    References
    ----------
    Yu. E. Nesterov, "A method of solving a convex programming problem with convergence
    rate O(1/k^2)", *Dokl. Akad. Nauk SSSR* 269 (3), 543-547, 1983.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.neural.systems.history import Nesterov
    >>> p = nn.Tensor(np.array([1.0]), requires_grad=True)
    >>> p.grad = np.array([2.0])
    >>> Nesterov([p], lr=0.1, momentum=0.5).step()
    >>> bool(np.isclose(p.data[0], 1.0 - 0.1 * (2.0 + 0.5 * 2.0), rtol=1e-6))
    True
    """

    def __init__(self, params: Iterable[Tensor], lr: float = 0.01, momentum: float = 0.9) -> None:
        super().__init__(params, lr)
        _validation.probability(momentum, "momentum")
        self.momentum = float(momentum)
        self.velocity: list[Array] = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i: int, p: Tensor, g: Array) -> None:
        self.velocity[i] = self.momentum * self.velocity[i] + g
        p.data -= self.lr * (g + self.momentum * self.velocity[i])


class AdaGrad(Optimizer):
    """AdaGrad: each coordinate divided by the root of its summed squared gradients.

    ``s <- s + g^2``, ``p <- p - lr g / (sqrt(s) + eps)``. A coordinate that rarely gets
    a gradient keeps a large step; under a constant gradient the step falls as
    ``lr / sqrt(t)``.

    Parameters
    ----------
    params : iterable of Tensor
        Parameters to update, for example ``model.parameters()``.
    lr : float, default 0.01
        Learning rate.
    eps : float, default 1e-10
        Added to the denominator, to avoid a division by zero.

    References
    ----------
    J. Duchi, E. Hazan and Y. Singer, "Adaptive subgradient methods for online learning
    and stochastic optimization", *JMLR* 12, 2121-2159, 2011.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.neural.systems.history import AdaGrad
    >>> p = nn.Tensor(np.array([0.0, 0.0]), requires_grad=True)
    >>> p.grad = np.array([100.0, 0.01])
    >>> AdaGrad([p], lr=0.1).step()
    >>> bool(np.allclose(p.data, [-0.1, -0.1], rtol=1e-6))
    True
    """

    def __init__(self, params: Iterable[Tensor], lr: float = 0.01, eps: float = 1e-10) -> None:
        super().__init__(params, lr)
        _validation.positive(eps, "eps")
        self.eps = float(eps)
        self.square_sum: list[Array] = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i: int, p: Tensor, g: Array) -> None:
        self.square_sum[i] += g**2
        p.data -= self.lr * g / (np.sqrt(self.square_sum[i]) + self.eps)


class RMSProp(Optimizer):
    """RMSProp: each coordinate divided by a running root mean square of its gradient.

    ``s <- rho s + (1 - rho) g^2``, ``p <- p - lr g / (sqrt(s) + eps)``. The running mean
    forgets old gradients, so the step settles at ``lr`` instead of decaying to zero as
    in :class:`AdaGrad`. Adam adds momentum and a bias correction.

    Parameters
    ----------
    params : iterable of Tensor
        Parameters to update, for example ``model.parameters()``.
    lr : float, default 1e-3
        Learning rate.
    rho : float, default 0.9
        Decay rate of the running mean of the squared gradient.
    eps : float, default 1e-8
        Added to the denominator, to avoid a division by zero.

    References
    ----------
    T. Tieleman and G. Hinton, "Lecture 6.5 - RMSProp: divide the gradient by a running
    average of its recent magnitude", *Coursera: Neural Networks for Machine Learning*,
    2012.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.neural.systems.history import RMSProp
    >>> p = nn.Tensor(np.array([0.0]), requires_grad=True)
    >>> opt = RMSProp([p], lr=0.1, rho=0.75)
    >>> p.grad = np.array([3.0])
    >>> opt.step()
    >>> bool(np.isclose(p.data[0], -0.1 / np.sqrt(1 - 0.75), rtol=1e-6))
    True
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        rho: float = 0.9,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(params, lr)
        _validation.probability(rho, "rho")
        _validation.positive(eps, "eps")
        self.rho, self.eps = float(rho), float(eps)
        self.mean_square: list[Array] = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i: int, p: Tensor, g: Array) -> None:
        self.mean_square[i] = self.rho * self.mean_square[i] + (1 - self.rho) * g**2
        p.data -= self.lr * g / (np.sqrt(self.mean_square[i]) + self.eps)
