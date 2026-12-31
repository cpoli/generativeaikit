"""The neural tangent kernel of a network, and its infinite-width limit for two layers."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.core import ops
from generativeaikit.neural.core.tensor import Array, Tensor
from generativeaikit.neural.systems.module import Module

__all__ = ["NTKNet", "empirical_ntk", "relu_ntk"]


class NTKNet(Module):
    """A two-layer ReLU network in the parametrization of Jacot et al. (2018).

    ``f(x) = relu(x W) a / sqrt(width)`` with every weight drawn from ``N(0, 1)``. The
    factor ``1 / sqrt(width)`` sits in the forward pass and not in the weights, so the
    tangent kernel has a finite limit as the width grows (:func:`relu_ntk`).

    Parameters
    ----------
    in_features : int
        Number of inputs.
    width : int
        Number of hidden units.
    seed : int, optional
        Seed for the weights. Defaults to ``DEFAULT_SEED``.

    References
    ----------
    A. Jacot, F. Gabriel and C. Hongler, "Neural tangent kernel: convergence and
    generalization in neural networks", *NeurIPS* 31, 2018.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import NTKNet
    >>> NTKNet(3, 16, seed=0)(np.ones((5, 3))).shape
    (5,)
    """

    def __init__(self, in_features: int, width: int, seed: int = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(in_features, "in_features", minimum=1)
        _validation.integer(width, "width", minimum=1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.hidden = Tensor(rng.normal(size=(in_features, width)), requires_grad=True)
        self.readout = Tensor(rng.normal(size=(width, 1)), requires_grad=True)

    def forward(self, x: Tensor | Array) -> Tensor:
        """The scalar output for each row of ``x``.

        Parameters
        ----------
        x : Tensor or numpy.ndarray
            Inputs, of shape ``(n, in_features)``.

        Returns
        -------
        Tensor
            Outputs, of shape ``(n,)``.
        """
        x = x if isinstance(x, Tensor) else Tensor(x)
        width = self.readout.shape[0]
        out = ops.relu(ops.matmul(x, self.hidden)) / float(np.sqrt(width))
        return ops.reshape(ops.matmul(out, self.readout), (-1,))


def empirical_ntk(model: Module, x: Array) -> Array:
    """The tangent kernel ``K[i, j] = grad f(x_i) . grad f(x_j)`` of a scalar network.

    One backward pass per sample gives the rows of the Jacobian ``J`` over all the
    parameters, and ``K = J J^T``. The gradients stored in the model are cleared.

    Parameters
    ----------
    model : Module
        Network mapping ``n`` samples to ``n`` outputs, with samples treated separately.
    x : numpy.ndarray
        The ``n`` inputs, along the first axis.

    Returns
    -------
    numpy.ndarray
        The symmetric kernel, of shape ``(n, n)``.

    Raises
    ------
    ValueError
        The model does not return one number per sample.

    References
    ----------
    A. Jacot, F. Gabriel and C. Hongler, "Neural tangent kernel: convergence and
    generalization in neural networks", *NeurIPS* 31, 2018.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import NTKNet, empirical_ntk
    >>> empirical_ntk(NTKNet(2, 8, seed=0), np.eye(2)).shape
    (2, 2)
    """
    params = model.parameters()
    rows = []
    for i in range(len(x)):
        for p in params:
            p.grad = None
        out = model(Tensor(x[i : i + 1]))
        if out.size != 1:
            raise ValueError(f"empirical_ntk needs one output per sample, got {out.size}")
        out.sum().backward()
        rows.append(
            np.concatenate(
                [(np.zeros(p.shape) if p.grad is None else p.grad).ravel() for p in params]
            )
        )
    for p in params:
        p.grad = None
    jacobian = np.array(rows, dtype=np.float64)
    return np.asarray(jacobian @ jacobian.T)


def relu_ntk(x1: Array, x2: Array) -> Array:
    r"""The infinite-width tangent kernel of :class:`NTKNet`.

    With :math:`\theta` the angle between the two inputs, the readout and the hidden
    weights contribute the two terms of

    .. math::

        K(x, x') = \frac{\|x\| \|x'\|}{2\pi} \left[ \sin\theta
        + (\pi - \theta) \cos\theta \right]
        + \frac{\|x\| \|x'\|}{2\pi} (\pi - \theta) \cos\theta .

    Parameters
    ----------
    x1, x2 : numpy.ndarray
        Nonzero inputs, of shapes ``(n1, d)`` and ``(n2, d)``.

    Returns
    -------
    numpy.ndarray
        The kernel, of shape ``(n1, n2)``.

    References
    ----------
    Y. Cho and L. K. Saul, "Kernel methods for deep learning", *NeurIPS* 22, 2009.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import relu_ntk
    >>> k = relu_ntk(np.eye(2), np.eye(2))
    >>> bool(np.allclose(k, [[1.0, 0.5 / np.pi], [0.5 / np.pi, 1.0]], rtol=1e-6))
    True
    """
    norms = np.outer(np.linalg.norm(x1, axis=1), np.linalg.norm(x2, axis=1))
    if not norms.all():
        raise ValueError("relu_ntk needs nonzero inputs")
    cosine = np.clip(x1 @ x2.T / norms, -1.0, 1.0)
    theta = np.arccos(cosine)
    kernel = norms * (np.sin(theta) + 2 * (np.pi - theta) * cosine) / (2 * np.pi)
    return np.asarray(kernel)
