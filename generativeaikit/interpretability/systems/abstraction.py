"""Causal abstraction by interchange interventions (Geiger et al. 2021).

A network implements an algorithm if its internal states can stand in for the algorithm's
variables. The test: run a base input, overwrite part of a hidden layer with its value on a
source input, and check that the output is what the *algorithm* gives when the matching
variable is overwritten. The task is hierarchical equality, ``(a == b) == (c == d)``, whose
algorithm computes the two inner equalities first.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray
from generativeaikit.interpretability.utils.models import mlp_head, mlp_hidden

__all__ = [
    "align_subspace",
    "equality_inputs",
    "equality_label",
    "interchange",
    "interchange_accuracy",
    "train_equality",
]

N_SYMBOLS = 4


def equality_inputs(n: int, rng: np.random.Generator | int = 0) -> IntArray:
    """Rows ``a, b, c, d`` in which each pair is equal more than half of the time.

    Parameters
    ----------
    n : int
        Number of rows.
    rng : numpy.random.Generator or int, default 0
        Generator, or its seed.

    Returns
    -------
    numpy.ndarray of int
        ``(n, 4)`` symbols from 0 to 3.

    Examples
    --------
    >>> equality_inputs(5).shape
    (5, 4)
    """
    _validation.integer(n, "n", minimum=1)
    gen = np.random.default_rng(rng)
    x = gen.integers(0, N_SYMBOLS, (n, 4))
    copy = gen.random((n, 2)) < 0.5
    x[:, 1::2] = np.where(copy, x[:, ::2], x[:, 1::2])
    return x


def equality_label(base: IntArray, source: IntArray | None = None, variable: int = 0) -> IntArray:
    """What the algorithm answers, optionally with one variable taken from another input.

    Parameters
    ----------
    base : numpy.ndarray of int
        ``(n, 4)`` symbols.
    source : numpy.ndarray of int, optional
        ``(n, 4)`` symbols that set the overwritten variable; none is overwritten by default.
    variable : {0, 1}
        The variable to overwrite: ``a == b`` (the default) or ``c == d``.

    Returns
    -------
    numpy.ndarray of int
        ``(n,)`` answers, 1 where the two inner equalities agree.

    Examples
    --------
    >>> import numpy as np
    >>> base, source = np.array([[1, 1, 2, 2]]), np.array([[0, 3, 1, 1]])
    >>> equality_label(base).tolist(), equality_label(base, source, 0).tolist()
    ([1], [0])
    """
    if variable not in (0, 1):
        raise ValueError(f"variable must be 0 or 1, got {variable}")
    inner = base[:, ::2] == base[:, 1::2]
    if source is not None:
        inner[:, variable] = (source[:, ::2] == source[:, 1::2])[:, variable]
    out: IntArray = (inner[:, 0] == inner[:, 1]).astype(np.int64)
    return out


def _encode(x: IntArray) -> FloatArray:
    out: FloatArray = np.eye(N_SYMBOLS)[x].reshape(len(x), -1)
    return out


def _run_to(mlp: nn.MLP, x: IntArray, layer: int) -> nn.Tensor:
    h = nn.Tensor(_encode(x))
    for linear in mlp.layers[:layer]:
        h = nn.relu(linear(h))
    return h


def train_equality(
    interchange_layer: int | None = None,
    sizes: tuple[int, ...] = (64, 64, 64),
    steps: int = 1500,
    lr: float = 5e-3,
    seed: int = 0,
) -> nn.MLP:
    """Train a ReLU network on hierarchical equality, with or without interchange training.

    Interchange intervention training (Geiger et al. 2022) adds the test itself to the loss:
    the first half of a layer must act as ``a == b`` and the second half as ``c == d``.

    Parameters
    ----------
    interchange_layer : int, optional
        Hidden layer, from 1, to train this way; by default only the task is trained.
    sizes : tuple of int, optional
        Widths of the hidden layers; three of 64 by default.
    steps : int, default 1500
        Optimizer steps, on fresh batches of 128.
    lr : float, default 0.005
        Learning rate of AdamW.
    seed : int, default 0
        Seed of the initial weights and the batches.

    Returns
    -------
    ~generativeaikit.neural.MLP
        The network: 16 one-hot inputs, 2 logits.
    """
    _validation.integer(steps, "steps", minimum=1)
    net = nn.MLP([4 * N_SYMBOLS, *sizes, 2], activation="relu", rng=seed)
    opt = nn.AdamW(list(net.parameters()), lr=lr)
    rng = np.random.default_rng(seed + 1)
    layer = 1 if interchange_layer is None else interchange_layer
    head = mlp_head(net, layer)
    first = np.arange(sizes[layer - 1]) < sizes[layer - 1] // 2
    for _ in range(steps):
        base, source = equality_inputs(128, rng), equality_inputs(128, rng)
        h = _run_to(net, base, layer)
        loss = nn.cross_entropy(head(h), equality_label(base))
        if interchange_layer is not None:
            swap = _run_to(net, source, layer) - h
            for v, mask in enumerate((first, ~first)):
                out = head(h + swap * mask.astype(float))
                loss = loss + nn.cross_entropy(out, equality_label(base, source, v))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def interchange(
    mlp: nn.MLP, base: IntArray, source: IntArray, layer: int, basis: FloatArray
) -> FloatArray:
    """Logits for ``base`` with one subspace of a hidden layer taken from ``source``.

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        A network from :func:`train_equality`.
    base, source : numpy.ndarray of int
        ``(n, 4)`` symbols.
    layer : int
        Hidden layer, from 1.
    basis : numpy.ndarray
        ``(width, k)`` orthonormal columns spanning the subspace; columns of the identity swap
        single neurons.

    Returns
    -------
    numpy.ndarray
        ``(n, 2)`` logits.
    """
    h, s = (mlp_hidden(mlp, _encode(x), layer) for x in (base, source))
    with nn.no_grad():
        return mlp_head(mlp, layer)(nn.Tensor(h + (s - h) @ basis @ basis.T)).data


def interchange_accuracy(
    mlp: nn.MLP, layer: int, basis: FloatArray, variable: int = 0, n: int = 4000, seed: int = 0
) -> float:
    """How often the swapped network answers as the algorithm does with ``variable`` swapped.

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        A network from :func:`train_equality`.
    layer : int
        Hidden layer, from 1.
    basis : numpy.ndarray
        ``(width, k)`` orthonormal columns spanning the subspace to swap.
    variable : {0, 1}
        The algorithm's variable: ``a == b`` (the default) or ``c == d``.
    n : int, default 4000
        Number of base and source pairs.
    seed : int, default 0
        Seed of the pairs.

    Returns
    -------
    float
        Interchange intervention accuracy; about 0.5 for a subspace that does nothing.
    """
    rng = np.random.default_rng([seed, 1])
    base, source = equality_inputs(n, rng), equality_inputs(n, rng)
    answer = interchange(mlp, base, source, layer, basis).argmax(axis=1)
    return float((answer == equality_label(base, source, variable)).mean())


def align_subspace(
    mlp: nn.MLP,
    layer: int,
    k: int = 1,
    variable: int = 0,
    steps: int = 300,
    lr: float = 0.02,
    seed: int = 0,
) -> FloatArray:
    """Search for the ``k``-dimensional subspace that best plays the role of ``variable``.

    Distributed alignment search (Geiger et al. 2023): gradient descent on the subspace, with
    the network frozen, so that swapping it gives the algorithm's answers.

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        A network from :func:`train_equality`.
    layer : int
        Hidden layer, from 1.
    k : int, default 1
        Dimension of the subspace.
    variable : {0, 1}
        The algorithm's variable: ``a == b`` (the default) or ``c == d``.
    steps : int, default 300
        Optimizer steps, on fresh batches of 256 pairs.
    lr : float, default 0.02
        Learning rate of Adam; the basis is made orthonormal again after each step.
    seed : int, default 0
        Seed of the starting subspace and the pairs.

    Returns
    -------
    numpy.ndarray
        ``(width, k)`` orthonormal basis.
    """
    _validation.integer(k, "k", minimum=1)
    _validation.integer(steps, "steps", minimum=1)
    rng = np.random.default_rng(seed)
    head = mlp_head(mlp, layer)
    width = mlp.layers[layer - 1].weight.shape[1]
    basis = nn.Tensor(np.linalg.qr(rng.normal(size=(width, k)))[0], requires_grad=True)
    opt = nn.Adam([basis], lr=lr)
    for _ in range(steps):
        base, source = equality_inputs(256, rng), equality_inputs(256, rng)
        h, s = (mlp_hidden(mlp, _encode(x), layer) for x in (base, source))
        out = head(nn.Tensor(h) + (nn.Tensor(s - h) @ basis) @ basis.transpose())
        loss = nn.cross_entropy(out, equality_label(base, source, variable))
        opt.zero_grad()
        loss.backward()
        opt.step()
        basis.data = np.linalg.qr(basis.data)[0]
    found: FloatArray = basis.data
    return found
