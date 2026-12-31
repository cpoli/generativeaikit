"""Forward-mode automatic differentiation with dual numbers (Wengert 1964)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.neural.systems.history.base import ForwardGradient

__all__ = ["Dual", "dual_exp", "dual_log", "dual_sin", "dual_tanh", "forward_gradient", "jvp"]

Array = npt.NDArray[np.float64]


class Dual:
    """A value carried together with its tangent: ``value + tangent * epsilon``, ``epsilon^2 = 0``.

    Every operation applies the chain rule to the tangent as it computes the value, so
    one forward pass gives one directional derivative. Arithmetic with plain numbers and
    arrays, ``@`` with a constant matrix, :meth:`sum` and the ``dual_*`` functions are
    supported.

    Parameters
    ----------
    value, tangent : array_like
        Broadcast to a common shape.

    Examples
    --------
    >>> from generativeaikit.neural.systems.history import Dual
    >>> x = Dual(3.0, 1.0)  # seed dx/dx = 1
    >>> y = x * x + 2 * x
    >>> float(y.value), float(y.tangent)  # 15 and d/dx = 2x + 2
    (15.0, 8.0)
    """

    __slots__ = ("tangent", "value")
    __array_ufunc__ = None  # ndarray (op) Dual defers to the reflected method

    def __init__(self, value: npt.ArrayLike, tangent: npt.ArrayLike) -> None:
        v, t = np.broadcast_arrays(
            np.asarray(value, dtype=np.float64), np.asarray(tangent, dtype=np.float64)
        )
        self.value: Array = np.array(v)
        self.tangent: Array = np.array(t)

    def __repr__(self) -> str:
        return f"Dual(value={self.value!r}, tangent={self.tangent!r})"

    @staticmethod
    def _lift(other: object) -> Dual:
        if isinstance(other, Dual):
            return other
        value = np.asarray(other, dtype=np.float64)
        return Dual(value, np.zeros_like(value))

    def __add__(self, other: object) -> Dual:
        o = self._lift(other)
        return Dual(self.value + o.value, self.tangent + o.tangent)

    __radd__ = __add__

    def __neg__(self) -> Dual:
        return Dual(-self.value, -self.tangent)

    def __sub__(self, other: object) -> Dual:
        return self + (-self._lift(other))

    def __rsub__(self, other: object) -> Dual:
        return self._lift(other) + (-self)

    def __mul__(self, other: object) -> Dual:
        o = self._lift(other)
        return Dual(self.value * o.value, self.tangent * o.value + self.value * o.tangent)

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> Dual:
        o = self._lift(other)
        return Dual(
            self.value / o.value,
            (self.tangent * o.value - self.value * o.tangent) / o.value**2,
        )

    def __rtruediv__(self, other: object) -> Dual:
        return self._lift(other) / self

    def __pow__(self, power: float) -> Dual:
        p = float(power)
        return Dual(self.value**p, p * self.value ** (p - 1) * self.tangent)

    def __matmul__(self, matrix: npt.ArrayLike) -> Dual:
        m = np.asarray(matrix, dtype=np.float64)
        return Dual(self.value @ m, self.tangent @ m)

    def __rmatmul__(self, matrix: npt.ArrayLike) -> Dual:
        m = np.asarray(matrix, dtype=np.float64)
        return Dual(m @ self.value, m @ self.tangent)

    def sum(self) -> Dual:
        """The sum of all entries.

        Returns
        -------
        Dual
            Sums of the value and of the tangent.
        """
        return Dual(self.value.sum(), self.tangent.sum())


def _unary(x: Dual, value: Array, derivative: Array) -> Dual:
    return Dual(value, derivative * x.tangent)


def dual_exp(x: Dual) -> Dual:
    """``exp`` on a dual number.

    Parameters
    ----------
    x : Dual
        Argument.

    Returns
    -------
    Dual
        Value and tangent of the result.
    """
    e = np.exp(x.value)
    return _unary(x, e, e)


def dual_log(x: Dual) -> Dual:
    """``log`` on a dual number.

    Parameters
    ----------
    x : Dual
        Argument, with a positive value.

    Returns
    -------
    Dual
        Value and tangent of the result.
    """
    return _unary(x, np.log(x.value), 1.0 / x.value)


def dual_sin(x: Dual) -> Dual:
    """``sin`` on a dual number.

    Parameters
    ----------
    x : Dual
        Argument.

    Returns
    -------
    Dual
        Value and tangent of the result.
    """
    return _unary(x, np.sin(x.value), np.cos(x.value))


def dual_tanh(x: Dual) -> Dual:
    """``tanh`` on a dual number.

    Parameters
    ----------
    x : Dual
        Argument.

    Returns
    -------
    Dual
        Value and tangent of the result.
    """
    t = np.tanh(x.value)
    return _unary(x, t, 1.0 - t * t)


def jvp(f: Callable[[Dual], Dual], x: npt.ArrayLike, v: npt.ArrayLike) -> tuple[Array, Array]:
    """One forward pass: ``f(x)`` and the directional derivative ``J(x) v``.

    Parameters
    ----------
    f : callable
        Function of a :class:`Dual` that returns a :class:`Dual`.
    x : array_like
        Point at which to differentiate.
    v : array_like
        Direction, of the same shape as `x`.

    Returns
    -------
    value, derivative : numpy.ndarray
        ``f(x)`` and its derivative along `v`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import dual_sin, jvp
    >>> value, deriv = jvp(lambda d: dual_sin(d), np.array([0.0, np.pi]), np.ones(2))
    >>> np.round(deriv, 12)
    array([ 1., -1.])
    """
    out = f(Dual(x, v))
    if not isinstance(out, Dual):
        raise TypeError("f must return a Dual")
    return out.value, out.tangent


def forward_gradient(f: Callable[[Dual], Dual], x: np.ndarray) -> ForwardGradient:
    """The gradient of a scalar ``f`` by forward mode: one :func:`jvp` per coordinate.

    The cost grows with the number of inputs, which is why reverse mode (Linnainmaa
    1970), one sweep for the whole gradient, wins for training a network.

    Parameters
    ----------
    f : callable
        Scalar function of a :class:`Dual`.
    x : numpy.ndarray
        Point at which to differentiate.

    Returns
    -------
    ForwardGradient
        The value, the gradient and the number of passes: one per entry of `x`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import forward_gradient
    >>> g = forward_gradient(lambda d: (d * d).sum(), np.array([1.0, 2.0, 3.0]))
    >>> g.grad, g.passes
    (array([2., 4., 6.]), 3)
    """
    _validation.array(x, "x")
    x = np.asarray(x, dtype=np.float64)
    grad = np.empty(x.size)
    value = 0.0
    for i in range(x.size):
        e = np.zeros(x.size)
        e[i] = 1.0
        out, deriv = jvp(f, x, e.reshape(x.shape))
        if out.size != 1:
            raise ValueError("forward_gradient needs a scalar function")
        value, grad[i] = float(out), float(deriv)
    return ForwardGradient(value, grad.reshape(x.shape), x.size)
