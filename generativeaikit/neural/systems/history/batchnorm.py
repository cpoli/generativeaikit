"""Batch normalization (Ioffe and Szegedy 2015), composed from engine operations."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.neural.core.tensor import Tensor
from generativeaikit.neural.systems.module import Module

__all__ = ["BatchNorm1d", "batch_norm"]


def batch_norm(
    x: Tensor, gain: Tensor | None = None, bias: Tensor | None = None, eps: float = 1e-5
) -> Tensor:
    """Normalize each feature of ``x`` over the batch, then scale and shift.

    ``y = gain * (x - mean) / sqrt(var + eps) + bias``, with the mean and the biased
    variance taken over axis 0. The gradient flows through the batch statistics too, so
    each sample's output depends on the whole batch.

    Parameters
    ----------
    x : Tensor
        Shape ``(batch, features)``, ``batch >= 2``.
    gain, bias : Tensor, optional
        Shape ``(features,)``.
    eps : float

    Returns
    -------
    Tensor

    References
    ----------
    S. Ioffe and C. Szegedy, "Batch normalization: accelerating deep network training by
    reducing internal covariate shift", *ICML*, 2015.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.neural.systems.history import batch_norm
    >>> y = batch_norm(nn.Tensor([[1.0, 10.0], [3.0, 30.0]]))
    >>> np.round(y.data, 3)
    array([[-1., -1.],
           [ 1.,  1.]])
    """
    if not isinstance(x, Tensor) or x.ndim != 2:
        raise ValueError("batch_norm needs a 2D Tensor")
    if x.shape[0] < 2:
        raise ValueError("batch_norm needs at least 2 samples per batch")
    _validation.positive(eps, "eps")
    centered = x - x.mean(axis=0, keepdims=True)
    var = (centered * centered).mean(axis=0, keepdims=True)
    y = centered / (var + eps) ** 0.5
    if gain is not None:
        y = y * gain
    if bias is not None:
        y = y + bias
    return y


class BatchNorm1d(Module):
    """Batch normalization with learned gain and bias and running statistics.

    In training mode it normalizes with the batch statistics and updates the running
    mean and (unbiased) variance by ``running = (1 - momentum) running + momentum batch``;
    in evaluation mode it normalizes with the running statistics, so a single sample can
    be processed.

    Parameters
    ----------
    dim : int
    momentum : float
    eps : float

    Attributes
    ----------
    running_mean : numpy.ndarray
        Running batch mean. Not a parameter: the forward pass updates it, not the optimizer.
    running_var : numpy.ndarray
        Running batch variance, updated the same way.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.neural.systems.history import BatchNorm1d
    >>> bn = BatchNorm1d(2, momentum=1.0)
    >>> _ = bn(nn.Tensor([[0.0, 0.0], [2.0, 4.0]]))
    >>> bn.running_mean, bn.running_var
    (array([1., 2.]), array([2., 8.]))
    >>> bn.eval()(nn.Tensor([[1.0, 2.0]])).data
    array([[0., 0.]])
    """

    def __init__(self, dim: int, momentum: float = 0.1, eps: float = 1e-5) -> None:
        super().__init__()
        _validation.integer(dim, "dim", minimum=1)
        _validation.probability(momentum, "momentum")
        _validation.positive(eps, "eps")
        self.dim, self.momentum, self.eps = dim, momentum, eps
        self.gain = Tensor(np.ones(dim), requires_grad=True)
        self.bias = Tensor(np.zeros(dim), requires_grad=True)
        self.running_mean = np.zeros(dim)
        self.running_var = np.ones(dim)

    def forward(self, x: Tensor) -> Tensor:
        """Normalize ``x`` of shape ``(batch, dim)``.

        Parameters
        ----------
        x : Tensor
            Input, of shape ``(batch, dim)``.

        Returns
        -------
        Tensor
            Same shape as `x`.
        """
        if self.training:
            n = x.shape[0]
            y = batch_norm(x, self.gain, self.bias, self.eps)
            m = self.momentum
            mean = x.data.mean(axis=0)
            var = x.data.var(axis=0) * n / (n - 1)
            self.running_mean = (1 - m) * self.running_mean + m * mean
            self.running_var = (1 - m) * self.running_var + m * var
            return y
        scale = 1.0 / np.sqrt(self.running_var + self.eps)
        out: Tensor = (x - self.running_mean) * scale * self.gain + self.bias
        return out
