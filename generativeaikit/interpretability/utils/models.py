"""Small helpers on models and inputs shared by the attribution methods."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray

__all__ = ["class_logit", "grid_segments", "mlp_head", "mlp_hidden", "targets_of"]


def targets_of(target: int | IntArray, n: int) -> IntArray:
    """One class index per row, from a single index or an array.

    Parameters
    ----------
    target : int or numpy.ndarray of int
        One class for all rows, or ``(n,)``.
    n : int
        Number of rows.

    Returns
    -------
    numpy.ndarray of int
        ``(n,)`` class indices.

    Examples
    --------
    >>> targets_of(2, 3).tolist()
    [2, 2, 2]
    """
    out: IntArray = np.broadcast_to(np.asarray(target, dtype=np.int64), (n,)).copy()
    return out


def class_logit(logits: nn.Tensor, target: int | IntArray) -> nn.Tensor:
    """The sum over the batch of ``logits[i, target[i]]``, as a scalar tensor to differentiate.

    Parameters
    ----------
    logits : Tensor
        ``(n, c)`` logits.
    target : int or numpy.ndarray of int
        One class for all rows, or ``(n,)``.

    Returns
    -------
    Tensor
        The sum, a scalar.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> float(class_logit(nn.Tensor([[1.0, 2.0], [3.0, 4.0]]), [1, 0]).data)
    5.0
    """
    n, c = logits.shape
    onehot = np.eye(c)[targets_of(np.asarray(target), n)]
    out: nn.Tensor = (logits * onehot).sum()
    return out


def mlp_hidden(mlp: nn.MLP, x: FloatArray, layer: int) -> FloatArray:
    """Activations of ``mlp`` after hidden layer ``layer`` (0 is the input itself).

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        The network to run.
    x : numpy.ndarray
        ``(n, d)`` inputs.
    layer : int
        Number of hidden layers to apply.

    Returns
    -------
    numpy.ndarray
        ``(n, width)`` activations.

    Raises
    ------
    ValueError
        If the network has no such hidden layer.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> mlp_hidden(nn.MLP([3, 4, 2], rng=0), np.ones((5, 3)), 1).shape
    (5, 4)
    """
    _validation.integer(layer, "layer", minimum=0)
    if layer >= len(mlp.layers):
        raise ValueError(f"layer must be below {len(mlp.layers)}, got {layer}")
    act = getattr(nn, mlp.activation)
    h = nn.Tensor(np.asarray(x, dtype=float))
    with nn.no_grad():
        for linear in mlp.layers[:layer]:
            h = act(linear(h))
    return h.data


def mlp_head(mlp: nn.MLP, layer: int) -> Callable[[nn.Tensor], nn.Tensor]:
    """The rest of ``mlp`` from the activations after hidden layer ``layer`` to the logits.

    ``mlp_head(mlp, k)(mlp_hidden(mlp, x, k))`` equals ``mlp(x)``.

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        The network to split.
    layer : int
        Number of hidden layers to skip.

    Returns
    -------
    callable
        Maps ``(n, width)`` activations, as a tensor, to ``(n, c)`` logits.

    Raises
    ------
    ValueError
        If the network has no such hidden layer.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> m = nn.MLP([3, 4, 2], rng=0)
    >>> x = np.ones((1, 3))
    >>> bool(np.allclose(mlp_head(m, 1)(nn.Tensor(mlp_hidden(m, x, 1))).data, m(nn.Tensor(x)).data))
    True
    """
    _validation.integer(layer, "layer", minimum=0)
    if layer >= len(mlp.layers):
        raise ValueError(f"layer must be below {len(mlp.layers)}, got {layer}")
    act = getattr(nn, mlp.activation)
    rest = mlp.layers[layer:]

    def head(h: nn.Tensor) -> nn.Tensor:
        for i, linear in enumerate(rest):
            h = linear(h)
            if i < len(rest) - 1:
                h = act(h)
        return h

    return head


def grid_segments(size: int = 8, patch: int = 4, channels: int = 3) -> IntArray:
    """Superpixel labels of a flattened ``(size, size, channels)`` image cut into square patches.

    ``patch=4`` on an ``8 x 8`` image gives the four quadrants, few enough for exact
    Shapley values.

    Parameters
    ----------
    size : int, default 8
        Height and width of the image, in pixels.
    patch : int, default 4
        Side of each square patch, in pixels.
    channels : int, default 3
        Values per pixel.

    Returns
    -------
    numpy.ndarray of int
        ``(size * size * channels,)`` patch index of each input, row by row from 0.

    Raises
    ------
    ValueError
        If ``patch`` does not divide ``size``.

    Examples
    --------
    >>> grid_segments(4, 2, 1).reshape(4, 4).tolist()[0]
    [0, 0, 1, 1]
    """
    _validation.integer(size, "size", minimum=1)
    _validation.integer(patch, "patch", minimum=1)
    if size % patch:
        raise ValueError(f"patch {patch} does not divide size {size}")
    rows = np.arange(size) // patch
    labels = rows[:, None] * (size // patch) + rows[None, :]
    out: IntArray = np.repeat(labels[:, :, None], channels, axis=2).reshape(-1).astype(np.int64)
    return out
