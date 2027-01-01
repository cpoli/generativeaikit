"""Module surgery: find, replace and probe the linear layers of an engine model."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

__all__ = ["get_submodule", "linear_layers", "record_inputs", "set_submodule"]

Array = npt.NDArray[Any]


def _walk(module: nn.Module, prefix: str) -> Iterator[tuple[str, nn.Module]]:
    for name, child in module.children():
        yield prefix + name, child
        yield from _walk(child, f"{prefix}{name}.")


def linear_layers(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    """Every :class:`~generativeaikit.neural.Linear` inside ``model``, as ``(dotted.name, layer)``.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The model to search, at any depth; ``model`` itself is not included.

    Returns
    -------
    list of tuple
        ``(name, layer)`` pairs in definition order; the layers are not copies.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> [n for n, _ in ef.linear_layers(nn.MLP([2, 3, 1], rng=0))]
    ['layers.0', 'layers.1']
    """
    return [(name, m) for name, m in _walk(model, "") if isinstance(m, nn.Linear)]


def get_submodule(model: nn.Module, name: str) -> nn.Module:
    """The sub-module at a dotted ``name`` such as ``"blocks.0.attn.qkv"``.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The model to search.
    name : str
        Attribute names and list indices joined by dots, as :func:`linear_layers` gives
        them.

    Returns
    -------
    generativeaikit.neural.Module
        The sub-module itself, not a copy.

    Raises
    ------
    KeyError
        No sub-module has that name.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> type(ef.get_submodule(nn.MLP([2, 3, 1], rng=0), "layers.1")).__name__
    'Linear'
    """
    for path, module in _walk(model, ""):
        if path == name:
            return module
    raise KeyError(f"no sub-module named {name!r}")


def set_submodule(model: nn.Module, name: str, module: nn.Module) -> None:
    """Replace the sub-module at a dotted ``name`` (an attribute or a list item).

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The model to change, in place.
    name : str
        Dotted name of an existing sub-module.
    module : generativeaikit.neural.Module
        Its replacement.

    Raises
    ------
    KeyError
        No sub-module has that name.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> mlp = nn.MLP([2, 3, 1], rng=0)
    >>> ef.set_submodule(mlp, "layers.1", nn.Linear(3, 1, bias=False, rng=1))
    >>> mlp.num_parameters()
    12
    """
    get_submodule(model, name)  # raises KeyError for an unknown name
    parent_name, _, leaf = name.rpartition(".")
    if leaf.isdigit():
        holder_name, _, _ = parent_name.rpartition(".")
        holder = get_submodule(model, holder_name) if holder_name else model
        items = getattr(holder, parent_name.rpartition(".")[2])
        items[int(leaf)] = module
        return
    setattr(get_submodule(model, parent_name) if parent_name else model, leaf, module)


def record_inputs(
    model: nn.Module, names: Sequence[str], run: Callable[[], object]
) -> dict[str, Array]:
    """The inputs that the layers ``names`` receive while ``run()`` executes.

    Each layer's input ``(..., in)`` is flattened to rows ``(n, in)``; this is the
    calibration matrix ``X`` of OBS, GPTQ, SparseGPT and AWQ.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The model that holds the layers; it is left as it was.
    names : sequence of str
        Dotted names of the layers to record.
    run : callable
        Called once without arguments and without gradients; it must call ``model`` so
        that every named layer runs.

    Returns
    -------
    dict of str to numpy.ndarray
        Layer name to its ``(n, in)`` inputs, in call order.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> mlp = nn.MLP([2, 3, 1], rng=0)
    >>> X = ef.record_inputs(mlp, ["layers.0"], lambda: mlp(nn.Tensor(np.ones((4, 2)))))
    >>> X["layers.0"].shape
    (4, 2)
    """
    seen: dict[str, list[Array]] = {name: [] for name in names}
    layers = {name: get_submodule(model, name) for name in names}
    for name, layer in layers.items():
        forward = type(layer).forward

        def spy(x: nn.Tensor, *a: Any, _f: Any = forward, _l: Any = layer, _n: str = name) -> Any:
            seen[_n].append(x.data.reshape(-1, x.shape[-1]).copy())
            return _f(_l, x, *a)

        layer.forward = spy  # type: ignore[method-assign]
    try:
        with nn.no_grad():
            run()
    finally:
        for layer in layers.values():
            del layer.forward
    return {name: np.concatenate(rows) for name, rows in seen.items()}
