"""Gradient norms per layer: vanishing gradients (Hochreiter 1991) and residual paths."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.core.tensor import Tensor
from generativeaikit.neural.systems.history.base import LayerGradients
from generativeaikit.neural.systems.history.initialization import (
    Initializer,
    _check_activation,
    build_stack,
)
from generativeaikit.neural.systems.init import xavier_normal

__all__ = ["layer_gradient_norms"]


def layer_gradient_norms(
    depth: int,
    width: int = 32,
    activation: str = "tanh",
    residual: bool = False,
    init: Initializer = xavier_normal,
    n: int = 64,
    seed: int = DEFAULT_SEED,
) -> LayerGradients:
    """The gradient norm reaching every layer of a fresh deep network.

    Layers are ``h = act(h W)``, or ``h = h + act(h W)`` with ``residual=True`` (He et
    al. 2016). The loss ``mean(sum(h_L * G, axis=1))`` with a fixed Gaussian ``G`` keeps
    the output gradient independent of depth, so the norms show only what the layers do
    to it on the way back. One reverse sweep of the engine gives the gradient with
    respect to every layer input and every weight matrix.

    Parameters
    ----------
    depth, width : int
    activation : str
        ``"linear"``, ``"relu"``, ``"sigmoid"`` or ``"tanh"``.
    residual : bool
    init : callable
        Weight initializer.
    n : int
        Batch size.
    seed : int

    Returns
    -------
    LayerGradients

    Notes
    -----
    With linear activations and :func:`orthogonal` weights, ``dL/dh_l = G Q / n`` and
    ``dL/dW_l = P^T X^T G Q / n`` for orthogonal ``P`` and ``Q``, so every layer has
    exactly the norms ``||G||_F / n`` and ``||X^T G||_F / n``.

    References
    ----------
    S. Hochreiter, "Untersuchungen zu dynamischen neuronalen Netzen", Diploma thesis,
    Technische Universitat Munchen, 1991.

    Examples
    --------
    >>> from generativeaikit.neural.systems.history import layer_gradient_norms
    >>> g = layer_gradient_norms(10, activation="sigmoid")
    >>> g.norms.shape, bool(g.ratio < 1e-3)
    ((10,), True)
    """
    act = _check_activation(activation)
    _validation.integer(n, "n", minimum=1)
    layers = build_stack(depth, width, init, seed)
    rng = np.random.default_rng(seed + 1)
    h = Tensor(rng.normal(size=(n, width)), requires_grad=True)
    inputs = []
    for layer in layers:
        h.retain_grad()
        inputs.append(h)
        z = act(layer(h))
        h = h + z if residual else z
    loss = (h * rng.normal(size=(n, width))).sum() / n
    loss.backward()
    norms = np.array([np.linalg.norm(t.grad) for t in inputs])
    weight_norms = np.array([np.linalg.norm(layer.weight.grad) for layer in layers])
    return LayerGradients(norms, weight_norms, activation, bool(residual))
