"""Gradient and perturbation attributions for a classifier on flat inputs.

``model`` is anything mapping a :class:`~generativeaikit.neural.Tensor` ``(n, d)`` to logits
``(n, c)``. Saliency (Simonyan et al. 2013) is the input gradient; occlusion (Zeiler and
Fergus 2014) the drop when a patch is blanked; the deconvnet and guided backpropagation
replace the ReLU's backward rule; integrated gradients (Sundararajan et al. 2017) average
the gradient along the straight path from a baseline, so they sum to the change in output.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray
from generativeaikit.interpretability.utils.models import class_logit, targets_of

__all__ = ["deconvnet", "input_gradient", "integrated_gradients", "occlusion", "saliency"]

Model = Callable[[nn.Tensor], nn.Tensor]


def input_gradient(model: Model, x: FloatArray, target: int | IntArray) -> FloatArray:
    """``d logit[target] / d x`` for each row of ``x``.

    Parameters
    ----------
    model : callable
        Maps a ``(n, d)`` tensor to ``(n, c)`` logits, one row at a time (no batch statistics).
    x : numpy.ndarray
        ``(n, d)`` inputs.
    target : int or numpy.ndarray of int
        The class to explain: one for all rows, or ``(n,)``.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` gradients.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> lin = nn.Linear(2, 2, rng=0)
    >>> g = input_gradient(lin, np.ones((1, 2)), 1)
    >>> bool(np.allclose(g[0], lin.weight.data[:, 1]))
    True
    """
    x = _validation.array(np.asarray(x, dtype=float), "x", ndim=2)
    xt = nn.Tensor(x, requires_grad=True)
    class_logit(model(xt), targets_of(target, len(x))).backward()
    assert xt.grad is not None
    grad: FloatArray = xt.grad.copy()
    return grad


def saliency(model: Model, x: FloatArray, target: int | IntArray, channels: int = 1) -> FloatArray:
    """The saliency map of Simonyan et al.: ``max`` over channels of ``|gradient|``.

    Parameters
    ----------
    model, x, target
        As for :func:`input_gradient`.
    channels : int, default 1
        Trailing channels of each flattened pixel (3 for RGB).

    Returns
    -------
    numpy.ndarray
        ``(n, d // channels)`` non-negative saliencies, one per pixel.
    """
    g = np.abs(input_gradient(model, x, target))
    return g.reshape(len(g), -1, channels).max(axis=2)


def occlusion(
    model: Model,
    x: FloatArray,
    target: int | IntArray,
    segments: IntArray,
    baseline: float | FloatArray = 0.0,
) -> FloatArray:
    """Drop in the target logit when each segment is replaced by the baseline.

    Parameters
    ----------
    model, x, target
        As for :func:`input_gradient`.
    segments : numpy.ndarray of int
        ``(d,)`` segment index of each input, from 0 (see
        :func:`~generativeaikit.interpretability.utils.models.grid_segments`).
    baseline : float or numpy.ndarray, default 0.0
        What replaces a hidden input: one value, or ``(d,)``.

    Returns
    -------
    numpy.ndarray
        ``(n, n_segments)`` drops, positive where hiding the segment hurts the prediction.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> f = lambda t: t @ nn.Tensor(np.array([[1.0], [2.0]]))
    >>> occlusion(f, np.ones((1, 2)), 0, np.array([0, 1])).tolist()
    [[1.0, 2.0]]
    """
    x = _validation.array(np.asarray(x, dtype=float), "x", ndim=2)
    segments = np.asarray(segments)
    t = targets_of(target, len(x))
    rows = np.arange(len(x))
    base = np.broadcast_to(np.asarray(baseline, dtype=float), x.shape[1:])
    with nn.no_grad():
        full = model(nn.Tensor(x)).data[rows, t]
        out = np.empty((len(x), int(np.max(segments)) + 1))
        for s in range(out.shape[1]):
            hidden = np.where(segments == s, base, x)
            out[:, s] = full - model(nn.Tensor(hidden)).data[rows, t]
    return out


def deconvnet(
    mlp: nn.MLP, x: FloatArray, target: int | IntArray, rule: str = "deconvnet"
) -> FloatArray:
    """Project the target logit back to the input of a ReLU ``mlp`` with a modified ReLU.

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        A network with ReLU activations.
    x : numpy.ndarray
        ``(n, d)`` inputs.
    target : int or numpy.ndarray of int
        The class to explain: one for all rows, or ``(n,)``.
    rule : {"deconvnet", "guided", "gradient"}
        The backward rule at each ReLU for the incoming signal ``g`` and the forward
        pre-activation ``z``: ``relu(g)`` (Zeiler and Fergus 2014, the default), ``relu(g) * (z >
        0)`` (guided backpropagation, Springenberg et al. 2015) or ``g * (z > 0)`` (the true
        gradient).

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` projections, in the units of a gradient.

    Raises
    ------
    ValueError
        If ``mlp`` does not use ReLU, or ``rule`` is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> m = nn.MLP([3, 4, 2], activation="relu", rng=0)
    >>> x = np.ones((1, 3))
    >>> bool(np.allclose(deconvnet(m, x, 0, "gradient"), input_gradient(m, x, 0)))
    True
    """
    if mlp.activation != "relu":
        raise ValueError(f"the deconvnet needs a ReLU MLP, not {mlp.activation!r}")
    if rule not in ("deconvnet", "guided", "gradient"):
        raise ValueError(f"rule must be 'deconvnet', 'guided' or 'gradient', got {rule!r}")
    h = _validation.array(np.asarray(x, dtype=float), "x", ndim=2)
    pre = []
    for i, layer in enumerate(mlp.layers):
        z = h @ layer.weight.data + (0.0 if layer.bias is None else layer.bias.data)
        if i < len(mlp.layers) - 1:
            pre.append(z)
            z = np.maximum(z, 0.0)
        h = z
    g = np.eye(h.shape[1])[targets_of(target, len(h))]
    for i in range(len(mlp.layers) - 1, -1, -1):
        g = g @ mlp.layers[i].weight.data.T
        if i > 0:
            z = pre[i - 1]
            if rule == "deconvnet":
                g = np.maximum(g, 0.0)
            elif rule == "guided":
                g = np.maximum(g, 0.0) * (z > 0)
            else:
                g = g * (z > 0)
    return g


def integrated_gradients(
    model: Model,
    x: FloatArray,
    target: int | IntArray,
    baseline: float | FloatArray = 0.0,
    steps: int = 32,
) -> FloatArray:
    """Integrated gradients with a midpoint rule of ``steps`` points.

    ``(x - x') * mean_k grad f(x' + a_k (x - x'))``; the attributions of a row sum to
    ``f(x) - f(x')`` up to the quadrature error (exactly for a linear model). That
    *completeness* axiom is what saliency lacks.

    Parameters
    ----------
    model, x, target
        As for :func:`input_gradient`.
    baseline : float or numpy.ndarray, default 0.0
        The reference input ``x'``: one value, ``(d,)`` or ``(n, d)``.
    steps : int, default 32
        Points of the midpoint rule; more steps mean a smaller quadrature error.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` attributions.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> m = nn.MLP([3, 8, 2], rng=0)
    >>> x = np.array([[1.0, -2.0, 0.5]])
    >>> a = integrated_gradients(m, x, 1, steps=64)
    >>> gap = m(nn.Tensor(x)).data[0, 1] - m(nn.Tensor(np.zeros((1, 3)))).data[0, 1]
    >>> bool(abs(a.sum() - gap) < 1e-3)
    True
    """
    _validation.integer(steps, "steps", minimum=1)
    x = _validation.array(np.asarray(x, dtype=float), "x", ndim=2)
    base = np.broadcast_to(np.asarray(baseline, dtype=float), x.shape)
    alphas = (np.arange(steps) + 0.5) / steps
    path = base[None] + alphas[:, None, None] * (x - base)[None]
    t = np.tile(targets_of(target, len(x)), steps)
    grads = input_gradient(model, path.reshape(-1, x.shape[1]), t).reshape(path.shape)
    out: FloatArray = (x - base) * grads.mean(axis=0)
    return out
