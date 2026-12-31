"""Editing and steering a model through its activations.

ROME (Meng et al. 2022) treats an MLP's output matrix as a linear associative memory
``v = k W``: to make key ``k*`` (the subject) recall a new value ``v*`` it applies the
rank-one update that changes ``k* W`` exactly and other keys as little as possible under
their covariance ``C``. Activation addition (Turner et al. 2023) and representation
engineering (Zou et al. 2023) instead add or read a direction in the residual stream,
found from the difference between paired prompts.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray
from generativeaikit.interpretability.systems.hooks import Hook, hooks, run_with_cache
from generativeaikit.interpretability.systems.transformer import HookedTransformer

__all__ = [
    "add_vector_hook",
    "mlp_keys",
    "reading_vector",
    "rome_edit",
    "rome_update",
    "steering_vector",
]


def rome_update(
    W: FloatArray, b: FloatArray, key: FloatArray, value: FloatArray, C: FloatArray
) -> FloatArray:
    """The rank-one ROME update of a layer ``out = k @ W + b`` so that ``key`` maps to ``value``.

    ``W' = W + u r^T / (u^T k)`` with ``u = C^{-1} k`` and ``r = value - (k W + b)``.

    Parameters
    ----------
    W : numpy.ndarray
        ``(d_key, d_out)`` weights of the layer.
    b : numpy.ndarray
        ``(d_out,)`` bias of the layer.
    key : numpy.ndarray
        ``(d_key,)`` input ``k`` to remap.
    value : numpy.ndarray
        ``(d_out,)`` output wanted for ``key``.
    C : numpy.ndarray
        ``(d_key, d_key)`` covariance of typical keys, invertible; it steers the update away from
        them.

    Returns
    -------
    numpy.ndarray
        ``(d_key, d_out)`` new weights ``W'``.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> W, b, k, v = rng.normal(size=(3, 2)), np.zeros(2), rng.normal(size=3), np.ones(2)
    >>> bool(np.allclose(k @ rome_update(W, b, k, v, np.eye(3)) + b, v))
    True
    """
    k = np.asarray(key, dtype=float)
    u = np.linalg.solve(np.asarray(C, dtype=float), k)
    r = np.asarray(value, dtype=float) - (k @ W + b)
    out: FloatArray = W + np.outer(u, r) / float(u @ k)
    return out


def mlp_keys(model: HookedTransformer, ids: IntArray, layer: int) -> FloatArray:
    """The MLP's hidden activations ``gelu(W_in x + b)`` in one block.

    These are the *keys* that the output matrix maps to values.

    Parameters
    ----------
    model : HookedTransformer
        A model with MLPs.
    ids : numpy.ndarray of int
        ``(B, T)`` tokens.
    layer : int
        The block to read.

    Returns
    -------
    numpy.ndarray
        ``(B, T, 4 * d_model)`` activations.

    Raises
    ------
    ValueError
        If the block has no MLP.
    """
    block = model.blocks[layer]
    if block.mlp is None:
        raise ValueError(f"block {layer} has no MLP")
    name = f"blocks.{layer}.hook_mlp_in"
    with nn.no_grad():
        _, cache = run_with_cache(model, ids, names=[name])
        hidden = block.mlp.layers[0](nn.Tensor(cache[name]))
        out: FloatArray = getattr(nn, block.mlp.activation)(hidden).data
    return out


def rome_edit(
    model: HookedTransformer,
    ids: IntArray,
    new_object: int,
    layer: int,
    subject_position: int,
    stats_ids: IntArray,
    steps: int = 100,
    lr: float = 0.1,
    ridge: float = 1e-2,
) -> HookedTransformer:
    """Rewrite one fact: return a copy of ``model`` that answers ``ids`` with ``new_object``.

    Parameters
    ----------
    model : HookedTransformer
        The model to edit; it is not changed.
    ids : numpy.ndarray of int
        ``(1, T)`` tokens of the prompt; the answer is read at the last position.
    new_object : int
        The token that should become the answer.
    layer : int
        The block whose MLP output matrix is edited.
    subject_position : int
        The subject's last token, where the key is read.
    stats_ids : numpy.ndarray of int
        ``(n, T)`` prompts for the key covariance ``C = K^T K / n + ridge I``.
    steps : int, default 100
        Adam steps on the value: a vector ``delta`` added to the MLP output at the subject so the
        new object wins, giving ``v* = v + delta``.
    lr : float, default 0.1
        Learning rate of those steps.
    ridge : float, default 0.01
        Added to the diagonal of ``C`` to keep it invertible.

    Returns
    -------
    HookedTransformer
        An edited deep copy.

    Raises
    ------
    ValueError
        If the block has no MLP.
    """
    _validation.integer(steps, "steps", minimum=1)
    key = mlp_keys(model, ids, layer)[0, subject_position]
    out_name = f"blocks.{layer}.hook_mlp_out"
    with nn.no_grad():
        _, cache = run_with_cache(model, ids, names=[out_name])
    value = cache[out_name][0, subject_position]
    delta = nn.Tensor(np.zeros(model.d_model), requires_grad=True)
    mask = np.zeros((1, ids.shape[1], 1))
    mask[0, subject_position] = 1.0

    def shift(out: nn.Tensor, name: str) -> nn.Tensor:
        return out + nn.Tensor(mask) * delta

    opt = nn.Adam([delta], lr=lr)
    for _ in range(steps):
        with hooks(model, {out_name: shift}):
            logits = model(ids)[:, -1]
        loss = nn.cross_entropy(logits, np.array([new_object]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    keys = mlp_keys(model, stats_ids, layer).reshape(-1, key.shape[0])
    C = keys.T @ keys / len(keys) + ridge * np.eye(len(key))
    edited = copy.deepcopy(model)
    mlp = edited.blocks[layer].mlp
    assert mlp is not None
    proj = mlp.layers[-1]
    bias = np.zeros(model.d_model) if proj.bias is None else proj.bias.data
    proj.weight.data = rome_update(proj.weight.data, bias, key, value + delta.data, C)
    return edited


def steering_vector(
    model: HookedTransformer,
    positive: IntArray,
    negative: IntArray,
    name: str,
    position: int = -1,
) -> FloatArray:
    """Mean activation difference at ``name`` and ``position`` between paired prompts.

    Activation addition (Turner et al. 2023) adds this vector back during a run.

    Parameters
    ----------
    model : HookedTransformer
        The model to read.
    positive : numpy.ndarray of int
        ``(B, T)`` prompts that show the behaviour.
    negative : numpy.ndarray of int
        ``(B, T)`` paired prompts that do not.
    name : str
        The hook point to read, for example ``"blocks.0.hook_resid_post"``.
    position : int, default -1
        The token position to read; the last by default.

    Returns
    -------
    numpy.ndarray
        ``(d,)`` mean of positive minus negative activations.

    Examples
    --------
    >>> import numpy as np
    >>> m = HookedTransformer(5, 8, 1, 2, 4, seed=0)
    >>> v = steering_vector(m, np.array([[1, 2]]), np.array([[1, 2]]), "blocks.0.hook_resid_post")
    >>> float(np.abs(v).max())
    0.0
    """
    with nn.no_grad():
        _, a = run_with_cache(model, positive, names=[name])
        _, b = run_with_cache(model, negative, names=[name])
    out: FloatArray = (a[name][:, position] - b[name][:, position]).mean(axis=0)
    return out


def add_vector_hook(
    vector: FloatArray, scale: float = 1.0, positions: Sequence[int] | None = None
) -> Hook:
    """A hook that adds ``scale * vector`` to an activation.

    Parameters
    ----------
    vector : numpy.ndarray
        ``(d,)`` direction to add.
    scale : float, default 1.0
        Its multiplier; negative values steer the other way.
    positions : sequence of int, optional
        Positions (axis 1) to change; all by default.

    Returns
    -------
    callable
        A hook for :func:`~generativeaikit.interpretability.hooks`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> hook = add_vector_hook(np.ones(2), 2.0, positions=[1])
    >>> hook(nn.Tensor(np.zeros((1, 2, 2))), "x").data[0].tolist()
    [[0.0, 0.0], [2.0, 2.0]]
    """
    v = scale * np.asarray(vector, dtype=float)

    def hook(out: nn.Tensor, name: str) -> nn.Tensor:
        if positions is None:
            return out + nn.Tensor(v)
        mask = np.zeros((out.shape[1], 1))
        mask[list(positions)] = 1.0
        return out + nn.Tensor(mask * v)

    return hook


def reading_vector(differences: FloatArray) -> FloatArray:
    """The first principal direction of paired activation differences, as a unit vector.

    Representation engineering's reading vector (Zou et al. 2023), signed so that the
    mean difference projects positively.

    Parameters
    ----------
    differences : numpy.ndarray
        ``(n, d)`` activation differences, one per pair of prompts. They are not centred.

    Returns
    -------
    numpy.ndarray
        ``(d,)`` unit vector.

    Examples
    --------
    >>> import numpy as np
    >>> d = np.array([[2.0, 0.1], [3.0, -0.1], [2.5, 0.0]])
    >>> bool(reading_vector(d)[0] > 0.99)
    True
    """
    d = _validation.array(np.asarray(differences, dtype=float), "differences", ndim=2)
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    v = vt[0]
    out: FloatArray = v if d.mean(axis=0) @ v >= 0 else -v
    return out
