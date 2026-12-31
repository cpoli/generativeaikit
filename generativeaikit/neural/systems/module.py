"""The :class:`Module` base class: parameters found by attribute, saved by name."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from generativeaikit.neural.core.tensor import Array, Tensor

__all__ = ["Module"]


class Module:
    """A layer or model: a callable that owns parameter tensors and sub-modules.

    Parameters are discovered, in attribute order, from every attribute that is a
    :class:`Tensor`, a :class:`Module`, or a list or tuple of modules. A tensor shared by
    two attributes (tied weights) is reported once, under its first name. Subclasses call
    ``super().__init__()`` first and implement :meth:`forward`; calling the module calls
    :meth:`forward`.

    Attributes
    ----------
    training : bool
        Training mode (the default) or evaluation mode; layers such as
        :class:`~generativeaikit.neural.Dropout` act only in training mode.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> layer = nn.Linear(3, 2, rng=0)
    >>> [name for name, _ in layer.named_parameters()]
    ['weight', 'bias']
    >>> layer.num_parameters()
    8
    """

    def __init__(self) -> None:
        self.training = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """The computation; subclasses override it."""
        raise NotImplementedError(f"{type(self).__name__} does not implement forward()")

    def children(self) -> Iterator[tuple[str, Module]]:
        """The direct sub-modules as ``(name, module)``; list items are named ``name.i``."""
        for name, value in vars(self).items():
            if isinstance(value, Module):
                yield name, value
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        yield f"{name}.{i}", item

    def named_parameters(self) -> Iterator[tuple[str, Tensor]]:
        """Every parameter as ``(dotted.name, tensor)``, each tensor once."""
        seen: set[int] = set()
        for name, t in self._walk(""):
            if id(t) not in seen:
                seen.add(id(t))
                yield name, t

    def _walk(self, prefix: str) -> Iterator[tuple[str, Tensor]]:
        for name, value in vars(self).items():
            if isinstance(value, Tensor):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value._walk(f"{prefix}{name}.")
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        yield from item._walk(f"{prefix}{name}.{i}.")

    def parameters(self) -> list[Tensor]:
        """Every parameter tensor, in :meth:`named_parameters` order.

        Returns
        -------
        list of Tensor
            In the order of :meth:`named_parameters`.
        """
        return [t for _, t in self.named_parameters()]

    def num_parameters(self) -> int:
        """The total number of scalar parameters.

        Returns
        -------
        int
            Total number of scalar parameters.
        """
        return sum(t.size for t in self.parameters())

    def zero_grad(self) -> None:
        """Clear the ``grad`` of every parameter."""
        for t in self.parameters():
            t.grad = None

    def train(self, mode: bool = True) -> Module:
        """Set training mode (or evaluation mode for ``False``) recursively; returns ``self``.

        Parameters
        ----------
        mode : bool, default True
            True for training mode, False for evaluation mode.

        Returns
        -------
        Module
            This module.
        """
        self.training = bool(mode)
        for _, child in self.children():
            child.train(mode)
        return self

    def eval(self) -> Module:
        """Set evaluation mode recursively; returns ``self``.

        Returns
        -------
        Module
            This module.
        """
        return self.train(False)

    def state_dict(self) -> dict[str, Array]:
        """A copy of every parameter's values, keyed by dotted name.

        Returns
        -------
        dict
            Copies of the arrays, keyed by dotted parameter name.
        """
        return {name: t.data.copy() for name, t in self.named_parameters()}

    def load_state_dict(self, state: Mapping[str, Array]) -> None:
        """Copy values into the parameters in place (so optimizers keep their references).

        Parameters
        ----------
        state : dict
            Arrays keyed by dotted parameter name, as :meth:`state_dict` returns them.

        Raises
        ------
        KeyError
            ``state`` misses a parameter or has an unknown name.
        ValueError
            A shape differs.
        """
        params = dict(self.named_parameters())
        missing = sorted(set(params) - set(state))
        unknown = sorted(set(state) - set(params))
        if missing or unknown:
            raise KeyError(f"state_dict mismatch: missing {missing}, unexpected {unknown}")
        for name, t in params.items():
            value = np.asarray(state[name])
            if value.shape != t.shape:
                raise ValueError(f"{name}: shape {value.shape} does not match {t.shape}")
        for name, t in params.items():
            np.copyto(t.data, state[name], casting="same_kind")
