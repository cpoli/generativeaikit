"""A tape-based reverse-mode automatic differentiation tensor.

Every operation on a :class:`Tensor` that requires a gradient records its parents and a
vector-Jacobian product (VJP) closure, building the evaluation trace that Wengert (1964)
wrote down by hand. :meth:`Tensor.backward` walks that trace once in reverse topological
order and pulls the adjoint back through each VJP: the reverse mode of Linnainmaa (1970),
whose cost is a small constant multiple of the forward pass whatever the number of inputs
(Griewank & Walther 2008, ch. 3-4).

References
----------
R. E. Wengert, "A simple automatic derivative evaluation program", *Communications of the
ACM* 7(8):463-464, 1964.

S. Linnainmaa, "The representation of the cumulative rounding error of an algorithm as a
Taylor expansion of the local rounding errors", MSc thesis, University of Helsinki, 1970.

A. Griewank and A. Walther, *Evaluating Derivatives: Principles and Techniques of
Algorithmic Differentiation*, 2nd ed., SIAM, 2008.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["Tensor", "is_grad_enabled", "no_grad"]

Array = npt.NDArray[Any]
VJP = Callable[[Array], Sequence["Array | None"]]

FLOAT_DTYPES = (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64))


class _Mode:
    enabled = True


_MODE = _Mode()


def is_grad_enabled() -> bool:
    """Whether new operations are recorded on the tape (see :class:`no_grad`).

    Returns
    -------
    bool
        False inside :func:`no_grad`, True otherwise.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.is_grad_enabled()
    True
    """
    return _MODE.enabled


class _GradMode(contextlib.ContextDecorator):
    """Set grad mode inside a ``with`` block or a decorated function, then restore it."""

    def __init__(self, enabled: bool) -> None:
        self._enabled = enabled
        self._previous: list[bool] = []  # a stack, so one instance can be re-entered

    def __enter__(self) -> None:
        self._previous.append(_MODE.enabled)
        _MODE.enabled = self._enabled

    def __exit__(self, *exc: object) -> None:
        _MODE.enabled = self._previous.pop()


class no_grad(_GradMode):
    """Record nothing on the tape: for evaluation, sampling and finite differences.

    Usable as a context manager or as a decorator; nesting restores the outer mode.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor([1.0, 2.0], requires_grad=True)
    >>> with nn.no_grad():
    ...     y = x * 2.0
    >>> y.requires_grad
    False
    """

    def __init__(self) -> None:
        super().__init__(False)


def _enable_grad() -> _GradMode:
    """Force recording on, even inside :class:`no_grad` (used by ``gradcheck``)."""
    return _GradMode(True)


def _as_float_array(data: object, dtype: npt.DTypeLike | None) -> Array:
    if dtype is not None:
        wanted = np.dtype(dtype)
        if wanted not in FLOAT_DTYPES:
            raise TypeError(f"Tensor dtype must be float16, float32 or float64, not {wanted}")
        return np.asarray(data, dtype=wanted)
    arr = np.asarray(data)
    if arr.dtype.kind in "biu":
        return arr.astype(np.float64)
    if arr.dtype not in FLOAT_DTYPES:
        raise TypeError(f"Tensor dtype must be float16, float32 or float64, not {arr.dtype}")
    return arr


class Tensor:
    """An ``ndarray`` with a gradient and a place on the autodiff tape.

    Parameters
    ----------
    data : array_like
        The values. Float16, float32 and float64 arrays are wrapped without a copy;
        booleans and integers become float64 (:data:`generativeaikit.constants.DEFAULT_DTYPE`).
    requires_grad : bool
        Whether :meth:`backward` should compute ``grad`` for this tensor.
    dtype : dtype, optional
        Cast to this float dtype.

    Attributes
    ----------
    data : numpy.ndarray
        The values.
    grad : numpy.ndarray or None
        The accumulated gradient of a leaf (or a :meth:`retain_grad` node) after
        :meth:`backward`, with the dtype of ``data``.
    requires_grad : bool
        Whether the tensor is on the tape.

    Raises
    ------
    TypeError
        The data or the requested dtype is not real (complex, string, object).

    Notes
    -----
    Reverse mode after Linnainmaa (1970) on a Wengert (1964) list; see the module
    docstring. New operations are built with :meth:`from_op`.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor([1.0, 2.0, 3.0], requires_grad=True)
    >>> (x * x).sum().backward()
    >>> x.grad
    array([2., 4., 6.])
    """

    __slots__ = ("data", "grad", "requires_grad", "_parents", "_vjp", "_retain")
    __array_ufunc__ = None  # ndarray (op) Tensor defers to the Tensor's reflected method

    def __init__(
        self, data: object, requires_grad: bool = False, dtype: npt.DTypeLike | None = None
    ) -> None:
        self.data: Array = _as_float_array(data, dtype)
        self.grad: Array | None = None
        self.requires_grad = bool(requires_grad)
        self._parents: tuple[Tensor | None, ...] = ()
        self._vjp: VJP | None = None
        self._retain = False

    @classmethod
    def from_op(cls, data: object, parents: Sequence[Tensor | None], vjp: VJP) -> Tensor:
        """Record a new operation: its output, its inputs and its VJP.

        The extension point for new ops. The result requires a gradient when grad mode
        is on and some parent does; otherwise nothing is recorded.

        Parameters
        ----------
        data : array_like
            The forward result.
        parents : sequence of Tensor or None
            The inputs; ``None`` marks a constant operand.
        vjp : callable
            Maps the output gradient ``g`` to one gradient (or ``None``) per parent,
            each with that parent's shape.

        Returns
        -------
        Tensor
            The result, linked to its parents when gradients are recorded and a parent needs one.

        Examples
        --------
        >>> import numpy as np
        >>> from generativeaikit import neural as nn
        >>> x = nn.Tensor([1.0, 2.0], requires_grad=True)
        >>> y = nn.Tensor.from_op(np.sin(x.data), (x,), lambda g: (g * np.cos(x.data),))
        >>> y.sum().backward()
        >>> bool(np.allclose(x.grad, np.cos([1.0, 2.0]), rtol=1e-6))
        True
        """
        out = cls(data)
        if _MODE.enabled and any(p is not None and p.requires_grad for p in parents):
            out.requires_grad = True
            out._parents = tuple(parents)
            out._vjp = vjp
        return out

    # --- array protocol --------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of ``data``."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """The number of dimensions of ``data``."""
        return self.data.ndim

    @property
    def size(self) -> int:
        """The number of elements of ``data``."""
        return self.data.size

    @property
    def dtype(self) -> np.dtype[Any]:
        """The float dtype of ``data``."""
        return self.data.dtype

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        body = np.array2string(self.data, separator=", ", prefix="Tensor(")
        dtype = "" if self.dtype == np.float64 else f", dtype={self.dtype}"
        grad = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({body}{dtype}{grad})"

    def item(self) -> float:
        """The single value of a one-element tensor as a Python float.

        Returns
        -------
        float
            The value.
        """
        return float(self.data.item())

    def numpy(self) -> Array:
        """The underlying array (not a copy).

        Returns
        -------
        numpy.ndarray
            The data itself, not a copy: writing to it changes the tensor.
        """
        return self.data

    def detach(self) -> Tensor:
        """A constant tensor sharing ``data``, cut off from the tape.

        Returns
        -------
        Tensor
            A constant that shares this tensor's data.
        """
        return Tensor(self.data)

    def retain_grad(self) -> Tensor:
        """Keep ``grad`` on this intermediate after :meth:`backward`; returns ``self``.

        Returns
        -------
        Tensor
            This tensor, so that calls can be chained.
        """
        self._retain = True
        return self

    # --- the reverse sweep -----------------------------------------------------------

    def _topological_order(self) -> list[Tensor]:
        """Nodes on the tape below ``self``, parents first (iterative depth-first search)."""
        order: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, finished = stack.pop()
            if finished:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if p is not None and p.requires_grad and id(p) not in visited:
                    stack.append((p, False))
        return order

    def backward(self, grad: npt.ArrayLike | None = None) -> None:
        """Accumulate ``d self / d leaf`` into the ``grad`` of every leaf below ``self``.

        Parameters
        ----------
        grad : array_like, optional
            The adjoint of ``self``; needed unless ``self`` has exactly one element.

        Raises
        ------
        RuntimeError
            ``self`` does not require a gradient.
        ValueError
            ``grad`` is missing for a non-scalar output, or has the wrong shape.

        Notes
        -----
        One reverse sweep in topological order (Griewank & Walther 2008, sec. 3.2).
        Leaf gradients accumulate in place across calls; intermediate adjoints are
        freed as soon as they have been pulled back, unless :meth:`retain_grad` was set.
        """
        if not self.requires_grad:
            raise RuntimeError("backward() needs a tensor with requires_grad=True")
        if grad is None:
            if self.size != 1:
                raise ValueError(
                    f"backward() without a gradient needs a scalar output, not shape {self.shape}"
                )
            seed = np.ones(self.shape, dtype=self.dtype)
        else:
            seed = np.asarray(grad, dtype=self.dtype)
            if seed.shape != self.shape:
                raise ValueError(f"grad has shape {seed.shape}, expected {self.shape}")
        grads: dict[int, Array] = {id(self): seed}
        owned: set[int] = set()  # adjoints this sweep allocated, safe to add into in place
        for node in reversed(self._topological_order()):
            g = grads.pop(id(node))
            if node._vjp is None or node._retain:
                if node.grad is None:
                    node.grad = np.array(g, dtype=node.dtype)
                else:
                    node.grad += g
            if node._vjp is None:
                continue
            for p, pg in zip(node._parents, node._vjp(g), strict=True):
                if p is None or pg is None or not p.requires_grad:
                    continue
                if pg.dtype != p.data.dtype:
                    pg = pg.astype(p.data.dtype)
                key = id(p)
                acc = grads.get(key)
                if acc is None:
                    grads[key] = pg
                elif key in owned:
                    acc += pg
                else:
                    grads[key] = np.asarray(acc + pg)
                    owned.add(key)

    # --- operators (see :mod:`generativeaikit.neural.core.ops`) --------------------------------

    def __add__(self, other: object) -> Tensor:
        return _ops.add(self, other)

    def __radd__(self, other: object) -> Tensor:
        return _ops.add(other, self)

    def __sub__(self, other: object) -> Tensor:
        return _ops.sub(self, other)

    def __rsub__(self, other: object) -> Tensor:
        return _ops.sub(other, self)

    def __mul__(self, other: object) -> Tensor:
        return _ops.mul(self, other)

    def __rmul__(self, other: object) -> Tensor:
        return _ops.mul(other, self)

    def __truediv__(self, other: object) -> Tensor:
        return _ops.div(self, other)

    def __rtruediv__(self, other: object) -> Tensor:
        return _ops.div(other, self)

    def __pow__(self, other: object) -> Tensor:
        return _ops.pow(self, other)

    def __rpow__(self, other: object) -> Tensor:
        return _ops.pow(other, self)

    def __matmul__(self, other: object) -> Tensor:
        return _ops.matmul(self, other)

    def __rmatmul__(self, other: object) -> Tensor:
        return _ops.matmul(other, self)

    def __neg__(self) -> Tensor:
        return _ops.neg(self)

    def __getitem__(self, index: Any) -> Tensor:
        return _ops.getitem(self, index)

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """See :func:`generativeaikit.neural.sum`.

        Parameters
        ----------
        axis : int, tuple of int or None, default None
            Axis or axes to reduce. None reduces over all of them.
        keepdims : bool, default False
            Keep the reduced axes, with length 1.

        Returns
        -------
        Tensor
            Sum over `axis`.
        """
        return _ops.sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """See :func:`generativeaikit.neural.mean`.

        Parameters
        ----------
        axis : int, tuple of int or None, default None
            Axis or axes to reduce. None reduces over all of them.
        keepdims : bool, default False
            Keep the reduced axes, with length 1.

        Returns
        -------
        Tensor
            Mean over `axis`.
        """
        return _ops.mean(self, axis=axis, keepdims=keepdims)

    def max(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """See :func:`generativeaikit.neural.max`.

        Parameters
        ----------
        axis : int, tuple of int or None, default None
            Axis or axes to reduce. None reduces over all of them.
        keepdims : bool, default False
            Keep the reduced axes, with length 1.

        Returns
        -------
        Tensor
            Maximum over `axis`.
        """
        return _ops.max(self, axis=axis, keepdims=keepdims)

    def reshape(self, *shape: Any) -> Tensor:
        """See :func:`generativeaikit.neural.reshape`; accepts ``reshape(2, 3)`` or ``reshape((2,
        3))``.

        Parameters
        ----------
        *shape : int or sequence of int
            New shape, as separate integers or one sequence. One entry may be -1.

        Returns
        -------
        Tensor
            The same values, in the new shape.
        """
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _ops.reshape(self, shape)

    def transpose(self, *axes: int) -> Tensor:
        """See :func:`generativeaikit.neural.transpose`; no arguments reverses the axes.

        Parameters
        ----------
        *axes : int
            Permutation of the axes. With none given, their order is reversed.

        Returns
        -------
        Tensor
            This tensor with its axes permuted.
        """
        return _ops.transpose(self, axes or None)

    def softmax(self, axis: int = -1) -> Tensor:
        """See :func:`generativeaikit.neural.softmax`.

        Parameters
        ----------
        axis : int, default -1
            Axis to normalize over.

        Returns
        -------
        Tensor
            Probabilities along `axis`, of the same shape.
        """
        return _ops.softmax(self, axis=axis)

    def log_softmax(self, axis: int = -1) -> Tensor:
        """See :func:`generativeaikit.neural.log_softmax`.

        Parameters
        ----------
        axis : int, default -1
            Axis to normalize over.

        Returns
        -------
        Tensor
            Log-probabilities along `axis`, of the same shape.
        """
        return _ops.log_softmax(self, axis=axis)

    def astype(self, dtype: npt.DTypeLike) -> Tensor:
        """See :func:`generativeaikit.neural.astype`.

        Parameters
        ----------
        dtype : dtype
            ``float16``, ``float32`` or ``float64``.

        Returns
        -------
        Tensor
            This tensor in the new precision.
        """
        return _ops.astype(self, dtype)


from generativeaikit.neural.core import ops as _ops  # noqa: E402  (ops needs Tensor defined first)
