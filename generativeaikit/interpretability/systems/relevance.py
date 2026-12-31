"""Layer-wise relevance propagation (Bach et al. 2015) and DeepLIFT (Shrikumar et al. 2017).

Both send a class score back through the network layer by layer under a conservation rule:
what a neuron receives, it hands on to its inputs in full. The result is a decomposition of
the score rather than its slope.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray
from generativeaikit.interpretability.utils.models import targets_of

__all__ = ["deeplift", "lrp"]


def _forward(mlp: nn.MLP, x: FloatArray) -> tuple[list[FloatArray], list[FloatArray]]:
    """Inputs ``a`` and pre-activations ``z`` of every layer."""
    if mlp.activation != "relu":
        raise ValueError(f"relevance needs a ReLU MLP, not {mlp.activation!r}")
    h = _validation.array(np.asarray(x, dtype=float), "x", ndim=2)
    inputs, pre = [], []
    for layer in mlp.layers:
        inputs.append(h)
        z = h @ layer.weight.data + (0.0 if layer.bias is None else layer.bias.data)
        pre.append(z)
        h = np.maximum(z, 0.0)
    return inputs, pre


def lrp(
    mlp: nn.MLP, x: FloatArray, target: int | IntArray, rule: str = "epsilon", eps: float = 1e-6
) -> FloatArray:
    """Relevance of every input for one class logit.

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        A network with ReLU activations.
    x : numpy.ndarray
        ``(n, d)`` inputs; the ``"zplus"`` rule is meant for non-negative ones.
    target : int or numpy.ndarray of int
        The class to explain: one for all rows, or ``(n,)``.
    rule : {"epsilon", "zplus"}
        How a neuron shares its relevance among its inputs ``a_i``: in proportion to
        ``a_i w_i`` (the default; the bias keeps its share), or to ``a_i max(w_i, 0)``, which
        gives maps without negative relevance.
    eps : float, default 1e-6
        Added to each denominator, with its sign. Larger values absorb weak relevance.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` relevances. For ``"zplus"``, and for ``"epsilon"`` without biases, they sum
        to the logit up to ``eps``.

    Raises
    ------
    ValueError
        If ``mlp`` does not use ReLU, or ``rule`` is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> m = nn.MLP([3, 8, 2], activation="relu", rng=0, bias=False)
    >>> x = np.array([[1.0, 2.0, 0.5]])
    >>> bool(np.isclose(lrp(m, x, 1).sum(), m(nn.Tensor(x)).data[0, 1], rtol=1e-4))
    True
    """
    if rule not in ("epsilon", "zplus"):
        raise ValueError(f"rule must be 'epsilon' or 'zplus', got {rule!r}")
    inputs, pre = _forward(mlp, x)
    pick = np.eye(pre[-1].shape[1])[targets_of(target, len(pre[-1]))]
    relevance = pick * pre[-1]
    for layer, a, z in zip(mlp.layers[::-1], inputs[::-1], pre[::-1], strict=True):
        w = layer.weight.data
        if rule == "zplus":
            w = np.maximum(w, 0.0)
            z = a @ w
        relevance = a * ((relevance / (z + eps * np.where(z >= 0, 1.0, -1.0))) @ w.T)
    return relevance


def deeplift(
    mlp: nn.MLP, x: FloatArray, target: int | IntArray, baseline: float | FloatArray = 0.0
) -> FloatArray:
    """DeepLIFT with the rescale rule: contributions to the difference from a reference.

    Each ReLU passes back the ratio ``(relu(z) - relu(z')) / (z - z')`` between the input and
    the reference run instead of its slope, so a saturated unit still gets credit.

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        A network with ReLU activations.
    x : numpy.ndarray
        ``(n, d)`` inputs.
    target : int or numpy.ndarray of int
        The class to explain: one for all rows, or ``(n,)``.
    baseline : float or numpy.ndarray, default 0.0
        The reference input ``x'``: one value, ``(d,)`` or ``(n, d)``.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` contributions; each row sums to ``f(x) - f(x')``.

    Raises
    ------
    ValueError
        If ``mlp`` does not use ReLU.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> m = nn.MLP([3, 8, 2], activation="relu", rng=0)
    >>> x = np.array([[1.0, -2.0, 0.5]])
    >>> gap = m(nn.Tensor(x)).data[0, 1] - m(nn.Tensor(np.zeros((1, 3)))).data[0, 1]
    >>> bool(np.isclose(deeplift(m, x, 1).sum(), gap))
    True
    """
    inputs, pre = _forward(mlp, x)
    base = np.broadcast_to(np.asarray(baseline, dtype=float), inputs[0].shape)
    _, pre0 = _forward(mlp, base)
    m = np.eye(pre[-1].shape[1])[targets_of(target, len(pre[-1]))]
    for i in range(len(mlp.layers) - 1, -1, -1):
        m = m @ mlp.layers[i].weight.data.T
        if i > 0:
            z, z0 = pre[i - 1], pre0[i - 1]
            gap = z - z0
            same = np.abs(gap) < 1e-9
            ratio = (np.maximum(z, 0.0) - np.maximum(z0, 0.0)) / np.where(same, 1.0, gap)
            m = m * np.where(same, z > 0, ratio)
    out: FloatArray = m * (inputs[0] - base)
    return out
