"""Hooks over any :class:`~generativeaikit.neural.Module`: read, cache and overwrite activations.

The engine is frozen, so nothing here changes it. A hook wraps one sub-module's
``forward`` on the *instance* for the length of a ``with`` block, so parameter names,
optimizers and saved weights are untouched. :class:`HookPoint` is an identity module that
models in this domain place at the activations worth naming (attention patterns, head
outputs, the residual stream), in the style of TransformerLens (Nanda and Bloom 2022).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import ActivationCache

__all__ = [
    "Hook",
    "HookPoint",
    "hook_names",
    "hooks",
    "named_modules",
    "patch_hook",
    "run_with_cache",
]

Hook = Callable[[nn.Tensor, str], "nn.Tensor | None"]
"""``hook(output, name)`` returns a replacement output, or ``None`` to keep it."""


class HookPoint(nn.Module):
    """An identity module that marks an activation for :func:`hooks` and the cache.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> HookPoint()(nn.Tensor(np.ones(2))).data.tolist()
    [1.0, 1.0]
    """

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Return ``x`` unchanged.

        Parameters
        ----------
        x : Tensor
            The activation, of any shape.

        Returns
        -------
        Tensor
            The same tensor.
        """
        return x


def named_modules(model: nn.Module) -> dict[str, nn.Module]:
    """Every sub-module of ``model`` by dotted name (the root itself is ``""``).

    Parameters
    ----------
    model : ~generativeaikit.neural.Module
        The root module.

    Returns
    -------
    dict
        ``{dotted name: module}``.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> sorted(named_modules(nn.MLP([2, 3, 1], rng=0)))
    ['', 'layers.0', 'layers.1']
    """
    out: dict[str, nn.Module] = {"": model}
    stack: list[tuple[str, nn.Module]] = [("", model)]
    while stack:
        prefix, module = stack.pop()
        for name, child in module.children():
            full = f"{prefix}{name}"
            out[full] = child
            stack.append((f"{full}.", child))
    return dict(sorted(out.items()))


def hook_names(model: nn.Module) -> list[str]:
    """The names of every :class:`HookPoint` in ``model``, sorted.

    Parameters
    ----------
    model : ~generativeaikit.neural.Module
        The root module.

    Returns
    -------
    list of str
        Dotted names, valid for :func:`hooks` and :func:`run_with_cache`.
    """
    return [n for n, m in named_modules(model).items() if isinstance(m, HookPoint)]


@contextmanager
def hooks(model: nn.Module, fns: Mapping[str, Hook]) -> Iterator[None]:
    """Run ``fns[name]`` on the output of sub-module ``name`` inside the ``with`` block.

    Parameters
    ----------
    model : ~generativeaikit.neural.Module
        The model to run inside the block.
    fns : mapping
        ``{dotted module name: hook}``; a hook is called as ``hook(output, name)`` and returns a
        replacement :class:`~generativeaikit.neural.Tensor` or ``None``. Hooks see and return
        tensors, so a replacement built from ``neural`` operations keeps gradients flowing.

    Raises
    ------
    KeyError
        A name is not a sub-module of ``model``.
    TypeError
        A hooked module returns something other than a tensor.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> mlp = nn.MLP([2, 3, 1], rng=0)
    >>> with hooks(mlp, {"layers.1": lambda out, name: out * 0.0}):
    ...     float(mlp(nn.Tensor(np.ones((1, 2)))).data[0, 0])
    0.0
    """
    modules = named_modules(model)
    unknown = sorted(set(fns) - set(modules))
    if unknown:
        raise KeyError(f"no sub-modules named {unknown}")
    saved: list[tuple[nn.Module, Any]] = []
    for name, fn in fns.items():
        module = modules[name]
        saved.append((module, vars(module).get("forward")))
        inner = module.forward

        def wrapper(
            *args: Any, _inner: Any = inner, _fn: Hook = fn, _name: str = name, **kwargs: Any
        ) -> nn.Tensor:
            out = _inner(*args, **kwargs)
            if not isinstance(out, nn.Tensor):
                raise TypeError(f"module {_name!r} returned {type(out).__name__}, not a Tensor")
            new = _fn(out, _name)
            return out if new is None else new

        setattr(module, "forward", wrapper)  # noqa: B010 (an instance attribute, not a method)
    try:
        yield
    finally:
        for module, previous in reversed(saved):
            if previous is None:
                del module.forward
            else:
                setattr(module, "forward", previous)  # noqa: B010


def run_with_cache(
    model: nn.Module,
    *args: Any,
    names: Sequence[str] | None = None,
    fns: Mapping[str, Hook] | None = None,
) -> tuple[Any, ActivationCache]:
    """Call ``model(*args)`` and record the outputs of the named sub-modules.

    Parameters
    ----------
    model : ~generativeaikit.neural.Module
        The model to call.
    *args
        The model's inputs.
    names : sequence of str, optional
        What to cache; every :class:`HookPoint` by default.
    fns : mapping, optional
        Extra hooks that run first (for example a patch), so the cache records what downstream
        modules actually saw.

    Returns
    -------
    tuple
        The model output and an :class:`~generativeaikit.interpretability.ActivationCache`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> out, cache = run_with_cache(nn.MLP([2, 3, 1], rng=0), nn.Tensor(np.ones((1, 2))),
    ...                            names=["layers.0"])
    >>> cache["layers.0"].shape
    (1, 3)
    """
    chosen = list(hook_names(model) if names is None else names)
    store: dict[str, np.ndarray] = {}
    extra = dict(fns or {})

    def record(out: nn.Tensor, name: str) -> nn.Tensor | None:
        new = extra[name](out, name) if name in extra else None
        store[name] = (out if new is None else new).data.copy()
        return new

    combined: dict[str, Hook] = {**extra, **{n: record for n in chosen}}
    with hooks(model, combined):
        output = model(*args)
    return output, ActivationCache(tuple(chosen), store)


def patch_hook(value: np.ndarray, index: Any = Ellipsis) -> Hook:
    """A hook that writes ``value[index]`` over ``output[index]`` (activation patching).

    Parameters
    ----------
    value : numpy.ndarray
        An activation of the same shape as the hooked output, usually from a cache of another run.
    index : optional
        Which entries to overwrite, as a NumPy index (for example ``(slice(None), -1, 2)`` for
        head 2 at the last position); all by default.

    Returns
    -------
    callable
        A hook for :func:`hooks`. It raises :class:`ValueError` when the hooked output does not
        have the shape of ``value``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> patch_hook(np.zeros(3), 1)(nn.Tensor(np.ones(3)), "x").data.tolist()
    [1.0, 0.0, 1.0]
    """
    source = np.asarray(value, dtype=float)

    def hook(out: nn.Tensor, name: str) -> nn.Tensor:
        if source.shape != out.shape:
            raise ValueError(f"patch for {name!r} has shape {source.shape}, not {out.shape}")
        mask = np.zeros(out.shape, dtype=bool)
        mask[index] = True
        return nn.where(mask, source, out)

    return hook
