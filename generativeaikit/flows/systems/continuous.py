"""Continuous normalizing flows: neural ODEs (Chen, Rubanova, Bettencourt and Duvenaud 2018)
and FFJORD (Grathwohl, Chen, Bettencourt, Sutskever and Duvenaud 2018).

A time-dependent field ``f(x, t)`` defines ``dx/dt = f`` from the base (``t = 0``) to
the data (``t = 1``). The instantaneous change of variables
``d log p(x(t)) / dt = -tr(df/dx)`` makes the log-density one more ODE coordinate, so
any field is a valid flow and no architecture constraint is needed. Neural ODEs
compute the trace exactly (``O(d)`` Jacobian columns); FFJORD replaces it by
Hutchinson's unbiased estimate ``eps^T (df/dx) eps`` with one Jacobian-vector product.

Both are integrated here with fixed-step RK4, and gradients flow by **direct
backpropagation through the solver**, not by the adjoint method: with a few dozen
steps on 2D data the tape is small, and its gradients are exact for the discretized
flow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import Flow, as_tensor
from generativeaikit.flows.systems.networks import TanhMLP

__all__ = ["CNF", "TRACES", "hutchinson_trace", "rademacher", "rk4"]

TRACES = ("exact", "hutchinson")
"""Trace estimators accepted by :class:`CNF`."""

State = tuple[nn.Tensor, ...]
Field = Callable[[State, float], State]


def rk4(field: Field, state: State, t0: float, t1: float, steps: int) -> State:
    """Integrate ``dy/dt = field(y, t)`` from ``t0`` to ``t1`` with ``steps`` RK4 steps.

    ``state`` is a tuple of tensors integrated jointly; ``t1 < t0`` integrates
    backwards. Every operation is recorded, so the result is differentiable.

    Parameters
    ----------
    field : callable
        ``field(state, t)`` returns the time derivative of each tensor in ``state``, as a
        tuple of the same length.
    state : tuple of Tensor
        The initial values.
    t0, t1 : float
        Start and end times.
    steps : int
        Number of equal steps, with four evaluations of ``field`` each.

    Returns
    -------
    tuple of Tensor
        The state at ``t1``, with the shapes of the initial one.

    Examples
    --------
    >>> (y,) = rk4(lambda s, t: (s[0],), (nn.Tensor(np.ones(1)),), 0.0, 1.0, 20)
    >>> round(float(y.data[0]), 6)  # e
    2.718282
    """
    h = (t1 - t0) / steps
    t = t0
    for _ in range(steps):
        k1 = field(state, t)
        k2 = field(tuple(s + k * (h / 2) for s, k in zip(state, k1, strict=True)), t + h / 2)
        k3 = field(tuple(s + k * (h / 2) for s, k in zip(state, k2, strict=True)), t + h / 2)
        k4 = field(tuple(s + k * h for s, k in zip(state, k3, strict=True)), t + h)
        state = tuple(
            s + (a + b * 2.0 + c * 2.0 + d) * (h / 6)
            for s, a, b, c, d in zip(state, k1, k2, k3, k4, strict=True)
        )
        t += h
    return state


def rademacher(shape: tuple[int, ...], seed: int | np.random.Generator) -> npt.NDArray[np.float64]:
    """Independent ``+1`` / ``-1`` signs with probability one half.

    Parameters
    ----------
    shape : tuple of int
        Shape of the output.
    seed : int or Generator
        Random seed or generator.

    Returns
    -------
    numpy.ndarray
        Signs of the given shape, as floats.

    Examples
    --------
    >>> sorted(set(rademacher((100,), 0).tolist()))
    [-1.0, 1.0]
    """
    gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    out: npt.NDArray[np.float64] = gen.integers(0, 2, size=shape).astype(np.float64) * 2 - 1
    return out


def hutchinson_trace(
    field: TanhMLP, x: nn.Tensor | npt.ArrayLike, t: float | None, eps: npt.ArrayLike
) -> nn.Tensor:
    """Hutchinson's estimate ``eps^T J eps`` of ``tr J`` with ``J = df/dx`` at each row.

    Unbiased whenever ``E[eps eps^T] = I`` (Rademacher or standard normal ``eps``).

    Parameters
    ----------
    field : TanhMLP
        A map from ``d`` to ``d`` dimensions.
    x : array_like or Tensor
        ``(n, d)`` points at which to take the Jacobian.
    t : float or None
        Time, for a time-dependent field; ``None`` means ``t = 0``.
    eps : array_like
        ``(n, d)`` probe vectors, or any shape that broadcasts to it.

    Returns
    -------
    Tensor
        ``(n,)`` estimates, one per row, each from a single probe.

    Examples
    --------
    >>> f = TanhMLP([2, 8, 2], rng=0)
    >>> x = np.zeros((1, 2))
    >>> signs = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]
    >>> est = [hutchinson_trace(f, x, None, [e]).item() for e in signs]
    >>> bool(np.isclose(np.mean(est), f.trace(nn.Tensor(x)).item()))
    True
    """
    xt = as_tensor(x)
    e = nn.Tensor(np.broadcast_to(np.asarray(eps, dtype=np.float64), xt.shape).copy())
    return (field.jvp(xt, e, t) * e).sum(axis=1)


class CNF(Flow):
    """A continuous normalizing flow ``dx/dt = f(x, t)``, base at ``t = 0``, data at ``t = 1``.

    Parameters
    ----------
    dim : int
        Dimension.
    hidden : sequence of int
        Hidden widths of the tanh field (ignored if ``field`` is given).
    steps : int
        RK4 steps over ``[0, 1]``.
    trace : {"exact", "hutchinson"}
        The neural ODE's exact trace, or FFJORD's Hutchinson estimate with one
        Rademacher ``eps`` per solve, drawn from the flow's own generator.
    field : TanhMLP or None
        A time-dependent field to wrap, for example one trained by flow matching.
    rng : Generator or int
        Initialization and noise seed.

    Raises
    ------
    ValueError
        An unknown ``trace`` or a field without a time input.

    Notes
    -----
    Gradients flow by direct backpropagation through RK4 (no adjoint).

    Examples
    --------
    >>> f = CNF(2, hidden=[8], steps=8, rng=0)
    >>> x = np.random.default_rng(1).normal(size=(3, 2))
    >>> bool(np.allclose(f.inverse(f.forward(x)).data, x, atol=1e-6))
    True
    """

    def __init__(
        self,
        dim: int,
        hidden: Sequence[int] = (32, 32),
        steps: int = 20,
        trace: str = "exact",
        field: TanhMLP | None = None,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if trace not in TRACES:
            raise ValueError(f"trace must be one of {TRACES}, not {trace!r}")
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.field = field if field is not None else TanhMLP([dim, *hidden, dim], True, rng=gen)
        if not self.field.time:
            raise ValueError("the field needs a time input (TanhMLP(..., time=True))")
        self.dim, self.steps, self.trace, self.gen = dim, steps, trace, gen

    def _solve(self, x: nn.Tensor, t0: float, t1: float) -> tuple[nn.Tensor, nn.Tensor]:
        if self.trace == "exact":
            div: Callable[[nn.Tensor, float], nn.Tensor] = self.field.trace
        else:
            eps = rademacher(x.shape, self.gen)

            def div(y: nn.Tensor, t: float) -> nn.Tensor:
                return hutchinson_trace(self.field, y, t, eps)

        def rhs(state: State, t: float) -> State:
            return self.field(state[0], t), div(state[0], t)

        y, ell = rk4(rhs, (x, nn.Tensor(np.zeros(x.shape[0]))), t0, t1, self.steps)
        return y, ell

    def forward_and_log_det(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        # integrating 1 -> 0 accumulates -int_0^1 tr dt = log |det dz/dx|
        """Integrate from data at ``t = 1`` back to the base at ``t = 0``.

        Parameters
        ----------
        x : Tensor
            ``(n, d)`` data points, one per row.

        Returns
        -------
        z : Tensor
            ``(n, d)`` base points.
        log_det : Tensor
            ``(n,)`` values of ``-int_0^1 tr(df/dx) dt``, in nats; a random, unbiased
            estimate of the exact-trace value when ``trace="hutchinson"``.
        """
        return self._solve(x, 1.0, 0.0)

    def inverse_and_log_det(self, z: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """Integrate from the base at ``t = 0`` to data at ``t = 1``.

        Parameters
        ----------
        z : Tensor
            ``(n, d)`` base points, one per row.

        Returns
        -------
        x : Tensor
            ``(n, d)`` data points.
        log_det : Tensor
            ``(n,)`` values of ``int_0^1 tr(df/dx) dt``, in nats; a random, unbiased estimate
            of the exact-trace value when ``trace="hutchinson"``.
        """
        return self._solve(z, 0.0, 1.0)
