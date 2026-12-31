"""The differentiable operations of :mod:`generativeaikit.neural`, each with its VJP.

Each op computes its forward result in NumPy and records a closure that maps the output
gradient ``g`` to one gradient per input: a row of the vector-Jacobian product in
reverse-mode differentiation (Linnainmaa 1970; Griewank & Walther 2008, ch. 3). Operands
may be :class:`~generativeaikit.neural.Tensor` objects, arrays or Python scalars; only tensors that
require a gradient get one. Binary ops broadcast like NumPy and sum the gradient back to
each operand's shape.

The set is deliberately small: everything in the kit (layers, attention, optimizers) is
composed from these, and new primitives use :meth:`Tensor.from_op`.
"""

from __future__ import annotations

import builtins
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.neural.core.tensor import FLOAT_DTYPES, Array, Tensor
from generativeaikit.neural.utils import recycled_empty, threaded_slices, threaded_ufunc

__all__ = [
    "abs",
    "add",
    "astype",
    "concat",
    "cross_entropy",
    "div",
    "dropout",
    "exp",
    "gelu",
    "getitem",
    "leaky_relu",
    "log",
    "log_softmax",
    "logsumexp",
    "masked_fill",
    "matmul",
    "max",
    "mean",
    "mul",
    "neg",
    "pow",
    "relu",
    "reshape",
    "sigmoid",
    "silu",
    "softmax",
    "softplus",
    "stack",
    "sub",
    "sum",
    "tanh",
    "transpose",
    "where",
]

Axis = int | tuple[int, ...] | None


def _split(x: object) -> tuple[Tensor | None, Any]:
    """(the tensor or None, the raw value) of an operand."""
    if isinstance(x, Tensor):
        return x, x.data
    return None, x


def _needs(t: Tensor | None) -> bool:
    return t is not None and t.requires_grad


def _unbroadcast(g: Array, shape: tuple[int, ...]) -> Array:
    """Sum ``g`` over the axes that broadcasting added or stretched, back to ``shape``."""
    if g.shape == shape:
        return g
    lead = g.ndim - len(shape)
    axes = tuple(range(lead)) + tuple(
        i + lead for i, n in enumerate(shape) if n == 1 and g.shape[i + lead] != 1
    )
    return g.sum(axis=axes, keepdims=True).reshape(shape)


def _keepdims(g: Array, ndim: int, axis: Axis, keepdims: bool) -> Array:
    """Reinsert the reduced axes of ``g`` as length-1 axes."""
    if keepdims:
        return g
    axes = tuple(range(ndim)) if axis is None else axis
    return np.expand_dims(g, axes)


# --- arithmetic -------------------------------------------------------------------------


def add(a: object, b: object) -> Tensor:
    """Elementwise ``a + b`` with broadcasting.

    Parameters
    ----------
    a, b : Tensor, array_like or float
        Operands, whose shapes broadcast against each other.

    Returns
    -------
    Tensor
        Result, of the broadcast shape.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.add(nn.Tensor([1.0, 2.0]), 1.0)
    Tensor([2., 3.])
    """
    ta, x = _split(a)
    tb, y = _split(b)
    sa, sb, na, nb = np.shape(x), np.shape(y), _needs(ta), _needs(tb)

    def vjp(g: Array) -> tuple[Array | None, Array | None]:
        return (_unbroadcast(g, sa) if na else None, _unbroadcast(g, sb) if nb else None)

    return Tensor.from_op(x + y, (ta, tb), vjp)


def sub(a: object, b: object) -> Tensor:
    """Elementwise ``a - b`` with broadcasting.

    Parameters
    ----------
    a, b : Tensor, array_like or float
        Operands, whose shapes broadcast against each other.

    Returns
    -------
    Tensor
        Result, of the broadcast shape.
    """
    ta, x = _split(a)
    tb, y = _split(b)
    sa, sb, na, nb = np.shape(x), np.shape(y), _needs(ta), _needs(tb)

    def vjp(g: Array) -> tuple[Array | None, Array | None]:
        return (_unbroadcast(g, sa) if na else None, _unbroadcast(-g, sb) if nb else None)

    return Tensor.from_op(x - y, (ta, tb), vjp)


def mul(a: object, b: object) -> Tensor:
    """Elementwise ``a * b`` with broadcasting.

    Parameters
    ----------
    a, b : Tensor, array_like or float
        Operands, whose shapes broadcast against each other.

    Returns
    -------
    Tensor
        Result, of the broadcast shape.
    """
    ta, x = _split(a)
    tb, y = _split(b)
    sa, sb, na, nb = np.shape(x), np.shape(y), _needs(ta), _needs(tb)

    def vjp(g: Array) -> tuple[Array | None, Array | None]:
        return (
            _unbroadcast(g * y, sa) if na else None,
            _unbroadcast(g * x, sb) if nb else None,
        )

    return Tensor.from_op(x * y, (ta, tb), vjp)


def div(a: object, b: object) -> Tensor:
    """Elementwise ``a / b`` with broadcasting.

    Parameters
    ----------
    a, b : Tensor, array_like or float
        Numerator and denominator, whose shapes broadcast against each other.

    Returns
    -------
    Tensor
        Result, of the broadcast shape.
    """
    ta, x = _split(a)
    tb, y = _split(b)
    sa, sb, na, nb = np.shape(x), np.shape(y), _needs(ta), _needs(tb)
    out = x / y

    def vjp(g: Array) -> tuple[Array | None, Array | None]:
        gx = g / y
        return (_unbroadcast(gx, sa) if na else None, _unbroadcast(-gx * out, sb) if nb else None)

    return Tensor.from_op(out, (ta, tb), vjp)


def neg(a: Tensor) -> Tensor:
    """Elementwise ``-a``.

    Parameters
    ----------
    a : Tensor, array_like or float
        Operand, of any shape.

    Returns
    -------
    Tensor
        Same shape as `a`.
    """
    return Tensor.from_op(-a.data, (a,), lambda g: (-g,))


def pow(a: object, b: object) -> Tensor:
    """Elementwise ``a ** b``; a tensor exponent needs a positive base.

    Parameters
    ----------
    a : Tensor, array_like or float
        Base. It must be positive where the exponent `b` is a tensor that needs a gradient.
    b : Tensor, array_like or float
        Exponent, which broadcasts against `a`.

    Returns
    -------
    Tensor
        Result, of the broadcast shape.

    Notes
    -----
    ``d/da = b a^(b-1)`` and ``d/db = a^b log a``; the log term is only computed when
    the exponent requires a gradient.
    """
    ta, x = _split(a)
    tb, y = _split(b)
    sa, sb, na, nb = np.shape(x), np.shape(y), _needs(ta), _needs(tb)
    out = x**y

    def vjp(g: Array) -> tuple[Array | None, Array | None]:
        return (
            _unbroadcast(g * y * x ** (y - 1), sa) if na else None,
            _unbroadcast(g * out * np.log(x), sb) if nb else None,
        )

    return Tensor.from_op(out, (ta, tb), vjp)


def matmul(a: object, b: object) -> Tensor:
    """Batched matrix product ``a @ b`` with broadcast batch axes.

    Both operands need at least 2 dimensions. When ``b`` is a 2-D weight shared across
    the batch, its gradient is one ``(k, n)`` product instead of a batched one.

    Parameters
    ----------
    a : Tensor or array_like
        Left operand, of shape ``(..., n, m)``.
    b : Tensor or array_like
        Right operand, of shape ``(..., m, p)``.

    Returns
    -------
    Tensor
        Product, of shape ``(..., n, p)``, with the leading axes broadcast.

    Raises
    ------
    ValueError
        An operand has fewer than 2 dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> nn.matmul(nn.Tensor(np.ones((2, 3))), nn.Tensor(np.ones((3, 1)))).shape
    (2, 1)
    """
    ta, x = _split(a)
    tb, y = _split(b)
    if np.ndim(x) < 2 or np.ndim(y) < 2:
        raise ValueError("matmul needs operands with at least 2 dimensions")
    sa, sb, na, nb = np.shape(x), np.shape(y), _needs(ta), _needs(tb)

    def grad_b(g: Array) -> Array:
        if len(sb) == 2:
            shared: Array = np.reshape(x, (-1, sa[-1])).T @ g.reshape(-1, sb[-1])
            return shared
        return _unbroadcast(np.swapaxes(x, -1, -2) @ g, sb)

    def vjp(g: Array) -> tuple[Array | None, Array | None]:
        return (
            _unbroadcast(g @ np.swapaxes(y, -1, -2), sa) if na else None,
            grad_b(g) if nb else None,
        )

    return Tensor.from_op(x @ y, (ta, tb), vjp)


# --- reductions -------------------------------------------------------------------------


def sum(x: Tensor, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Sum over ``axis`` (all axes by default).

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    axis : int, tuple of int or None, default None
        Axis or axes to reduce. None reduces over all of them.
    keepdims : bool, default False
        Keep the reduced axes, with length 1.

    Returns
    -------
    Tensor
        Sum over `axis`: a scalar tensor when `axis` is None and `keepdims` is False.
    """
    shape = x.shape

    def vjp(g: Array) -> tuple[Array]:
        return (np.broadcast_to(_keepdims(g, len(shape), axis, keepdims), shape),)

    out = np.sum(x.data, axis=axis, keepdims=keepdims)  # type: ignore[call-overload]
    return Tensor.from_op(out, (x,), vjp)


def mean(x: Tensor, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Mean over ``axis`` (all axes by default).

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    axis : int, tuple of int or None, default None
        Axis or axes to reduce. None reduces over all of them.
    keepdims : bool, default False
        Keep the reduced axes, with length 1.

    Returns
    -------
    Tensor
        Mean over `axis`: a scalar tensor when `axis` is None and `keepdims` is False.
    """
    shape = x.shape
    out = np.mean(x.data, axis=axis, keepdims=keepdims)  # type: ignore[call-overload]
    count = x.size // builtins.max(np.size(out), 1)

    def vjp(g: Array) -> tuple[Array]:
        return (np.broadcast_to(_keepdims(g / count, len(shape), axis, keepdims), shape),)

    return Tensor.from_op(out, (x,), vjp)


def max(x: Tensor, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """Maximum over ``axis``; tied maxima share the gradient equally.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    axis : int, tuple of int or None, default None
        Axis or axes to reduce. None reduces over all of them.
    keepdims : bool, default False
        Keep the reduced axes, with length 1.

    Returns
    -------
    Tensor
        Maximum over `axis`: a scalar tensor when `axis` is None and `keepdims` is False.
    """
    top = x.data.max(axis=axis, keepdims=True)

    def vjp(g: Array) -> tuple[Array]:
        mask = x.data == top
        share = _keepdims(g, x.ndim, axis, keepdims) / mask.sum(axis=axis, keepdims=True)
        return (mask * share,)

    out = top if keepdims else np.squeeze(top, axis=axis)
    return Tensor.from_op(out, (x,), vjp)


# --- shape ------------------------------------------------------------------------------


def reshape(x: Tensor, shape: tuple[int, ...]) -> Tensor:
    """``x`` with a new shape (one ``-1`` is inferred).

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    shape : sequence of int
        New shape. One entry may be -1, which is inferred from the size.

    Returns
    -------
    Tensor
        The same values, in the shape `shape`.
    """
    old = x.shape
    return Tensor.from_op(x.data.reshape(shape), (x,), lambda g: (g.reshape(old),))


def transpose(x: Tensor, axes: tuple[int, ...] | None = None) -> Tensor:
    """Permute the axes of ``x`` (reverse them by default).

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    axes : sequence of int, optional
        Permutation of the axes. The default reverses their order.

    Returns
    -------
    Tensor
        `x` with its axes permuted.
    """
    inverse = None if axes is None else tuple(np.argsort(axes))
    return Tensor.from_op(x.data.transpose(axes), (x,), lambda g: (g.transpose(inverse),))


def getitem(x: Tensor, index: Any) -> Tensor:
    """``x[index]`` for basic, integer-array and boolean indices.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    index : int, slice, tuple or numpy.ndarray
        Any NumPy index, basic or advanced.

    Returns
    -------
    Tensor
        The selected entries, of the shape NumPy gives ``x[index]``.

    Notes
    -----
    The gradient scatters ``g`` back into zeros; integer-array indices may repeat a
    position, so they accumulate with :func:`numpy.add.at`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> E = nn.Tensor(np.zeros((3, 2)), requires_grad=True)
    >>> E[np.array([0, 0, 2])].sum().backward()
    >>> E.grad[:, 0]
    array([2., 0., 1.])
    """
    parts = index if isinstance(index, tuple) else (index,)
    advanced = any(isinstance(i, (np.ndarray, list)) for i in parts)

    def vjp(g: Array) -> tuple[Array]:
        out = np.zeros_like(x.data)
        if isinstance(index, np.ndarray) and index.dtype.kind in "iu" and x.ndim == 2:
            # row lookup (an embedding): a flat 1-D scatter takes NumPy's fast add.at loop
            # and adds in the same order
            rows, width = x.shape
            row = index.astype(np.intp).reshape(-1, 1)
            flat = np.where(row < 0, row + rows, row) * width + np.arange(width)
            np.add.at(out.reshape(-1), flat.reshape(-1), g.reshape(-1))
        elif advanced:
            np.add.at(out, index, g)
        else:
            out[index] = g
        return (out,)

    return Tensor.from_op(x.data[index], (x,), vjp)


def concat(xs: list[Tensor], axis: int = 0) -> Tensor:
    """Join tensors along an existing axis.

    Parameters
    ----------
    xs : list of Tensor
        Tensors whose shapes agree except along `axis`.
    axis : int, default 0
        Existing axis to join along.

    Returns
    -------
    Tensor
        The joined tensor.
    """
    cuts = np.cumsum([x.shape[axis] for x in xs])[:-1]
    needs = [_needs(x) for x in xs]

    def vjp(g: Array) -> list[Array | None]:
        parts = np.split(g, cuts, axis=axis)
        return [p if n else None for p, n in zip(parts, needs, strict=True)]

    return Tensor.from_op(np.concatenate([x.data for x in xs], axis=axis), xs, vjp)


def stack(xs: list[Tensor], axis: int = 0) -> Tensor:
    """Join tensors along a new axis.

    Parameters
    ----------
    xs : list of Tensor
        Tensors of the same shape.
    axis : int, default 0
        Position of the new axis in the result.

    Returns
    -------
    Tensor
        The stacked tensor, with one more axis than the inputs.
    """
    needs = [_needs(x) for x in xs]

    def vjp(g: Array) -> list[Array | None]:
        parts = np.moveaxis(g, axis, 0)
        return [p if n else None for p, n in zip(parts, needs, strict=True)]

    return Tensor.from_op(np.stack([x.data for x in xs], axis=axis), xs, vjp)


# --- elementwise ------------------------------------------------------------------------


def exp(x: Tensor) -> Tensor:
    """Elementwise ``e ** x``.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.

    Returns
    -------
    Tensor
        Same shape as `x`.
    """
    out = np.exp(x.data)
    return Tensor.from_op(out, (x,), lambda g: (g * out,))


def log(x: Tensor) -> Tensor:
    """Elementwise natural logarithm.

    Parameters
    ----------
    x : Tensor
        Input, of any shape, with positive entries.

    Returns
    -------
    Tensor
        Same shape as `x`.
    """
    return Tensor.from_op(np.log(x.data), (x,), lambda g: (g / x.data,))


def tanh(x: Tensor) -> Tensor:
    """Elementwise hyperbolic tangent.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.

    Returns
    -------
    Tensor
        Same shape as `x`.
    """
    out = np.tanh(x.data)
    return Tensor.from_op(out, (x,), lambda g: (g * (1 - out * out),))


def _sigmoid(z: Array) -> Array:
    """``1 / (1 + e^-z)`` without overflow: only ``e^-|z|`` is ever evaluated."""
    e = np.exp(-np.abs(z))
    out: Array = np.where(z >= 0, 1 / (1 + e), e / (1 + e))
    return out


def sigmoid(x: Tensor) -> Tensor:
    """Elementwise logistic function, stable for large ``|x|``.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.

    Returns
    -------
    Tensor
        Same shape as `x`.
    """
    s = _sigmoid(x.data)
    return Tensor.from_op(s, (x,), lambda g: (g * s * (1 - s),))


def relu(x: Tensor) -> Tensor:
    """Elementwise ``max(x, 0)``; the gradient at 0 is taken to be 0.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.

    Returns
    -------
    Tensor
        Same shape as `x`.
    """
    return Tensor.from_op(np.maximum(x.data, 0), (x,), lambda g: (g * (x.data > 0),))


def leaky_relu(x: Tensor, slope: float = 0.2) -> Tensor:
    """Elementwise ``x`` for ``x > 0`` and ``slope * x`` elsewhere (Maas et al. 2013).

    The default slope is the DCGAN discriminator's (Radford et al. 2016).

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    slope : float, default 0.2
        Slope for negative inputs.

    Returns
    -------
    Tensor
        Same shape as `x`.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.leaky_relu(nn.Tensor([-1.0, 2.0])).data
    array([-0.2,  2. ])
    """
    d = np.where(x.data > 0, 1.0, slope).astype(x.data.dtype)
    return Tensor.from_op(x.data * d, (x,), lambda g: (g * d,))


def abs(x: Tensor) -> Tensor:
    """Elementwise ``|x|``; the gradient at 0 is taken to be 0.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.

    Returns
    -------
    Tensor
        Same shape as `x`.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.abs(nn.Tensor([-2.0, 3.0])).data
    array([2., 3.])
    """
    return Tensor.from_op(np.abs(x.data), (x,), lambda g: (g * np.sign(x.data),))


def softplus(x: Tensor) -> Tensor:
    """Elementwise ``log(1 + exp(x))``, computed without overflow; its derivative is the sigmoid.

    ``-log sigmoid(t) = softplus(-t)`` and ``-log(1 - sigmoid(t)) = softplus(t)``, so
    binary cross-entropies on logits are softplus terms (Dugas et al. 2001).

    Parameters
    ----------
    x : Tensor
        Input, of any shape.

    Returns
    -------
    Tensor
        Same shape as `x`.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.softplus(nn.Tensor([-800.0, 0.0, 800.0])).data.round(4)
    array([0.000e+00, 6.931e-01, 8.000e+02])
    """
    out = np.logaddexp(0, x.data)
    return Tensor.from_op(out, (x,), lambda g: (g * np.exp(x.data - out),))


_GELU_C = float(np.sqrt(2 / np.pi))
_GELU_K = 0.044715


def gelu(x: Tensor) -> Tensor:
    """Gaussian error linear unit, tanh approximation (as in GPT-2).

    .. math:: \\mathrm{GELU}(x) \\approx \\tfrac12 x\\left(1 + \\tanh\\left[\\sqrt{2/\\pi}
              \\,(x + 0.044715\\,x^3)\\right]\\right)

    Parameters
    ----------
    x : Tensor
        Input, of any shape.

    Returns
    -------
    Tensor
        Same shape as `x`.

    References
    ----------
    D. Hendrycks and K. Gimpel, "Gaussian Error Linear Units (GELUs)", arXiv:1606.08415,
    2016.
    """
    z = np.ascontiguousarray(x.data).reshape(-1)
    t, out = recycled_empty(z.shape, z.dtype), recycled_empty(z.shape, z.dtype)

    def forward(r: slice) -> None:
        zr, tr, outr = z[r], t[r], out[r]
        np.multiply(zr, zr, out=tr)  # z**3 takes NumPy's slow power loop
        tr *= _GELU_K
        tr += 1
        tr *= zr
        tr *= _GELU_C
        np.tanh(tr, out=tr)
        np.add(tr, 1, out=outr)
        outr *= zr
        outr *= 0.5

    threaded_slices(forward, z.size, z.size)

    def vjp(g: Array) -> tuple[Array]:
        # d/dz = 0.5 (1 + t) + out (1 - t) C (1 + 3 K z^2), since 0.5 z (1 - t^2) = out (1 - t)
        gf = np.ascontiguousarray(g).reshape(-1)
        d = recycled_empty(z.shape, z.dtype)

        def backward(r: slice) -> None:
            zr, tr, dr = z[r], t[r], d[r]
            s = np.subtract(1, tr)
            np.multiply(zr, zr, out=dr)
            dr *= 3 * _GELU_K * _GELU_C
            dr += _GELU_C
            dr *= out[r]
            dr *= s
            np.multiply(tr, 0.5, out=s)
            dr += s
            dr += 0.5
            dr *= gf[r]

        threaded_slices(backward, z.size, z.size)
        return (d.reshape(x.shape),)

    return Tensor.from_op(out.reshape(x.shape), (x,), vjp)


def silu(x: Tensor) -> Tensor:
    """Sigmoid linear unit ``x * sigmoid(x)`` (also called swish).

    Parameters
    ----------
    x : Tensor
        Input, of any shape.

    Returns
    -------
    Tensor
        Same shape as `x`.

    References
    ----------
    S. Elfwing, E. Uchibe and K. Doya, "Sigmoid-weighted linear units for neural network
    function approximation in reinforcement learning", *Neural Networks* 107:3-11, 2018.
    P. Ramachandran, B. Zoph and Q. V. Le, "Searching for activation functions",
    arXiv:1710.05941, 2017.
    """
    z = x.data
    s = _sigmoid(z)
    return Tensor.from_op(z * s, (x,), lambda g: (g * s * (1 + z * (1 - s)),))


# --- softmax family ---------------------------------------------------------------------


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """``exp(x) / sum(exp(x))`` along ``axis``, shifted by the maximum for stability.

    Parameters
    ----------
    x : Tensor
        Logits, of any shape.
    axis : int, default -1
        Axis to normalize over.

    Returns
    -------
    Tensor
        Probabilities that sum to 1 along `axis`, of the same shape as `x`.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.softmax(nn.Tensor([1000.0, 1000.0]))
    Tensor([0.5, 0.5])
    """
    e = np.exp(x.data - x.data.max(axis=axis, keepdims=True))
    s = e / e.sum(axis=axis, keepdims=True)

    def vjp(g: Array) -> tuple[Array]:
        gs = g * s
        return (gs - s * gs.sum(axis=axis, keepdims=True),)

    return Tensor.from_op(s, (x,), vjp)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """``x - logsumexp(x)`` along ``axis``, computed without overflow.

    Parameters
    ----------
    x : Tensor
        Logits, of any shape.
    axis : int, default -1
        Axis to normalize over.

    Returns
    -------
    Tensor
        Log-probabilities along `axis`, of the same shape as `x`.
    """
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    out = shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))

    def vjp(g: Array) -> tuple[Array]:
        return (g - np.exp(out) * g.sum(axis=axis, keepdims=True),)

    return Tensor.from_op(out, (x,), vjp)


def logsumexp(x: Tensor, axis: Axis = None, keepdims: bool = False) -> Tensor:
    """``log(sum(exp(x)))`` over ``axis``, shifted by the maximum for stability.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    axis : int, tuple of int or None, default None
        Axis or axes to reduce. None reduces over all of them.
    keepdims : bool, default False
        Keep the reduced axes, with length 1.

    Returns
    -------
    Tensor
        ``log(sum(exp(x)))`` over `axis`.
    """
    top = x.data.max(axis=axis, keepdims=True)
    lse = top + np.log(np.exp(x.data - top).sum(axis=axis, keepdims=True))

    def vjp(g: Array) -> tuple[Array]:
        return (_keepdims(g, x.ndim, axis, keepdims) * np.exp(x.data - lse),)

    out = lse if keepdims else np.squeeze(lse, axis=axis)
    return Tensor.from_op(out, (x,), vjp)


# --- selection, masking and dropout -----------------------------------------------------


def where(condition: npt.ArrayLike, a: object, b: object) -> Tensor:
    """``a`` where ``condition`` holds, else ``b``; all three broadcast together.

    Parameters
    ----------
    condition : array_like of bool
        Where True, take `a`; elsewhere take `b`. No gradient flows to it.
    a, b : Tensor, array_like or float
        Values to choose from. The three shapes broadcast against each other.

    Returns
    -------
    Tensor
        Result, of the broadcast shape.
    """
    cond = np.asarray(condition, dtype=bool)
    ta, x = _split(a)
    tb, y = _split(b)
    sa, sb, na, nb = np.shape(x), np.shape(y), _needs(ta), _needs(tb)

    def vjp(g: Array) -> tuple[Array | None, Array | None]:
        return (
            _unbroadcast(np.where(cond, g, 0), sa) if na else None,
            _unbroadcast(np.where(cond, 0, g), sb) if nb else None,
        )

    return Tensor.from_op(np.where(cond, x, y), (ta, tb), vjp)


def masked_fill(x: Tensor, mask: npt.ArrayLike, value: float) -> Tensor:
    """``x`` with ``value`` wherever ``mask`` is true, such as ``-inf`` for causal attention.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    mask : array_like of bool
        True at the entries to replace. It broadcasts to the shape of `x`.
    value : float
        Value written at the masked entries.

    Returns
    -------
    Tensor
        Same shape as `x`.

    Raises
    ------
    ValueError
        ``mask`` does not broadcast to the shape of ``x``.
    """
    m = np.asarray(mask, dtype=bool)
    if np.broadcast_shapes(m.shape, x.shape) != x.shape:
        raise ValueError(f"mask of shape {m.shape} must broadcast to the input's {x.shape}")
    out = np.where(m, x.dtype.type(value), x.data)
    return Tensor.from_op(out, (x,), lambda g: (np.where(m, 0, g),))


def dropout(x: Tensor, p: float, rng: np.random.Generator) -> Tensor:
    """Zero each entry with probability ``p`` and scale the rest by ``1 / (1 - p)``.

    Inverted dropout keeps the expected activation unchanged, so evaluation simply skips
    the call. ``p = 0`` returns ``x`` itself.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    p : float
        Probability of zeroing an entry, in ``[0, 1)``. With 0, `x` itself is returned.
    rng : numpy.random.Generator
        Source of the random mask.

    Returns
    -------
    Tensor
        Same shape as `x`.

    Raises
    ------
    TypeError
        ``rng`` is not a :class:`numpy.random.Generator`.
    ValueError
        ``p`` is outside ``[0, 1)``.

    References
    ----------
    N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov,
    "Dropout: a simple way to prevent neural networks from overfitting", *JMLR*
    15:1929-1958, 2014.
    """
    _validation.probability(p, "p")
    if p == 1:
        raise ValueError("dropout probability must be below 1")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if p == 0:
        return x
    scale = (rng.random(x.shape) >= p) * x.dtype.type(1 / (1 - p))
    scale = scale.astype(x.dtype, copy=False)
    return Tensor.from_op(x.data * scale, (x,), lambda g: (g * scale,))


# --- loss -------------------------------------------------------------------------------


def cross_entropy(logits: Tensor, targets: Array, ignore_index: int | None = None) -> Tensor:
    """Mean negative log-likelihood of integer ``targets`` under ``softmax(logits)``.

    Fused: the gradient is ``(softmax(logits) - onehot(targets)) / n`` directly, without
    building the log-softmax graph.

    Parameters
    ----------
    logits : Tensor
        Shape ``(..., C)``.
    targets : numpy.ndarray of int
        Shape ``(...)``, values in ``[0, C)`` or ``ignore_index``.
    ignore_index : int, optional
        Targets equal to this contribute neither loss nor gradient, and are left out of
        the mean (for padding).

    Returns
    -------
    Tensor
        The loss, a scalar.

    Raises
    ------
    TypeError
        ``targets`` is not an integer array.
    ValueError
        Wrong shape, a target out of range, or every target ignored.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> loss = nn.cross_entropy(nn.Tensor(np.zeros((2, 4))), np.array([1, 3]))
    >>> bool(np.isclose(loss.item(), np.log(4), rtol=1e-6))
    True
    """
    _validation.array(targets, "targets", shape=logits.shape[:-1], kind="iu")
    classes = logits.shape[-1]
    valid = np.ones(targets.shape, dtype=bool) if ignore_index is None else targets != ignore_index
    count = int(valid.sum())
    if count == 0:
        raise ValueError("every target is ignored")
    kept = targets[valid]
    if (kept < 0).any() or (kept >= classes).any():
        raise ValueError(f"targets must be in range [0, {classes})")
    safe = np.where(valid, targets, 0)
    shifted = logits.data - logits.data.max(axis=-1, keepdims=True)
    e = threaded_ufunc(np.exp, shifted)
    total = e.sum(axis=-1, keepdims=True)
    picked = np.take_along_axis(shifted, safe[..., None], axis=-1)[..., 0]
    nll = np.log(total[..., 0]) - picked
    loss = np.where(valid, nll, 0).sum() / count

    def vjp(g: Array) -> tuple[Array]:
        grad = e / total
        flat = grad.reshape(-1, classes)
        flat[np.arange(flat.shape[0]), safe.reshape(-1)] -= 1
        grad *= (valid * (g / count))[..., None]
        return (grad,)

    return Tensor.from_op(loss, (logits,), vjp)


# --- casting ----------------------------------------------------------------------------


def astype(x: Tensor, dtype: npt.DTypeLike) -> Tensor:
    """Cast to another float dtype; the gradient is cast back to the input's dtype.

    Parameters
    ----------
    x : Tensor
        Input, of any shape.
    dtype : dtype
        ``float16``, ``float32`` or ``float64``.

    Returns
    -------
    Tensor
        `x` in the new precision, or `x` itself if it already has it.

    Raises
    ------
    TypeError
        ``dtype`` is not float16, float32 or float64.
    """
    wanted = np.dtype(dtype)
    if wanted not in FLOAT_DTYPES:
        raise TypeError(f"astype needs float16, float32 or float64, not dtype {wanted}")
    if wanted == x.dtype:
        return x
    source = x.dtype
    return Tensor.from_op(x.data.astype(wanted), (x,), lambda g: (g.astype(source),))
