"""Pack the domain's models into checkpoint arrays and rebuild them.

A model is stored under a ``prefix`` as ``"{prefix}/config"`` (an int array: a kind code
then its constructor sizes) and one float32 array ``"{prefix}/{parameter}"`` per
parameter. :func:`unpack` rebuilds it in float64.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _checkpoints
from generativeaikit import neural as nn
from generativeaikit.interpretability.systems.attention import AttentionClassifier
from generativeaikit.interpretability.systems.dictionaries import SparseDictionary
from generativeaikit.interpretability.systems.grokking import ModularMLP
from generativeaikit.interpretability.systems.superposition import ToyModel
from generativeaikit.interpretability.systems.transformer import HookedTransformer

__all__ = ["checkpoint", "pack", "unpack"]

ACTIVATIONS = ("relu", "gelu", "tanh", "sigmoid", "silu")


def _config(model: nn.Module) -> list[int]:
    if isinstance(model, HookedTransformer):
        m = model
        return [0, m.vocab, m.d_model, m.n_layers, m.n_heads, m.context, m.mlp, m.norm, m.n_out]
    if isinstance(model, nn.MLP):
        sizes = [model.layers[0].weight.shape[0]] + [lin.weight.shape[1] for lin in model.layers]
        return [1, ACTIVATIONS.index(model.activation), *sizes]
    if isinstance(model, ModularMLP):
        return [2, model.p, model.embed.weight.shape[1], model.hidden.weight.shape[1]]
    if isinstance(model, ToyModel):
        return [3, *model.W.shape]
    if isinstance(model, SparseDictionary):
        return [4, *model.W_enc.shape, model.W_dec.shape[1]]
    if isinstance(model, AttentionClassifier):
        return [5, *model.embed.weight.shape]
    raise TypeError(f"cannot pack a {type(model).__name__}")


def _build(config: list[int]) -> nn.Module:
    kind, *c = config
    if kind == 0:
        return HookedTransformer(
            c[0], c[1], c[2], c[3], c[4], mlp=bool(c[5]), norm=bool(c[6]), n_out=c[7]
        )
    if kind == 1:
        return nn.MLP(c[1:], activation=ACTIVATIONS[c[0]])
    if kind == 2:
        return ModularMLP(*c)
    if kind == 3:
        return ToyModel(*c)
    if kind == 4:
        return SparseDictionary(*c)
    if kind == 5:
        return AttentionClassifier(*c)
    raise ValueError(f"unknown model kind {kind}")


def pack(model: nn.Module, prefix: str) -> dict[str, npt.NDArray[Any]]:
    """The arrays that store ``model`` under ``prefix``.

    Parameters
    ----------
    model : ~generativeaikit.neural.Module
        A model of one of the kinds the checkpoints use.
    prefix : str
        The name to store it under, so that one file can hold several models.

    Returns
    -------
    dict
        ``{key: array}``: the configuration, and the weights as float32.

    Raises
    ------
    TypeError
        If this kind of model cannot be packed.

    Examples
    --------
    >>> m = ToyModel(4, 2, seed=0)
    >>> sorted(pack(m, "toy"))
    ['toy/W', 'toy/b', 'toy/config']
    """
    out: dict[str, npt.NDArray[Any]] = {f"{prefix}/config": np.array(_config(model))}
    for name, value in model.state_dict().items():
        out[f"{prefix}/{name}"] = np.asarray(value, dtype=np.float32)
    return out


def unpack(arrays: Mapping[str, npt.NDArray[Any]], prefix: str) -> Any:
    """Rebuild the model stored under ``prefix`` (weights rounded to float32).

    Parameters
    ----------
    arrays : mapping
        ``{key: array}`` from :func:`pack` or :func:`checkpoint`.
    prefix : str
        The name the model was packed under.

    Returns
    -------
    ~generativeaikit.neural.Module
        The model, ready to run.

    Raises
    ------
    ValueError
        If the stored kind of model is unknown.

    Examples
    --------
    >>> import numpy as np
    >>> m = ToyModel(4, 2, seed=0)
    >>> bool(np.allclose(unpack(pack(m, "toy"), "toy").W.data, m.W.data, atol=1e-6))
    True
    """
    model = _build([int(v) for v in arrays[f"{prefix}/config"]])
    start = len(prefix) + 1
    state = {
        key[start:]: np.asarray(value, dtype=np.float64)
        for key, value in arrays.items()
        if key.startswith(f"{prefix}/") and key != f"{prefix}/config"
    }
    model.load_state_dict(state)
    return model


def checkpoint(slug: str) -> dict[str, npt.NDArray[Any]]:
    """Load ``generativeaikit/_checkpoints/interpretability_<slug>.npz``.

    Parameters
    ----------
    slug : str
        The part of the file name after ``interpretability_``.

    Returns
    -------
    dict
        ``{key: array}``, to be read with :func:`unpack`.
    """
    return _checkpoints.load(f"interpretability_{slug}")
