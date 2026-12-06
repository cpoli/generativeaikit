"""Check reverse-mode gradients against central finite differences."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.core.base import GradcheckResult
from generativeaikit.neural.core.tensor import Array, Tensor, _enable_grad, no_grad

__all__ = ["gradcheck"]


def _nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a non-negative real number")
    if not 0 <= value < float("inf"):
        raise ValueError(f"{name} must be non-negative and finite")


def gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    seed: int = DEFAULT_SEED,
) -> GradcheckResult:
    """Compare the VJPs behind ``fn(*inputs)`` with central differences in float64.

    The output is projected onto a fixed random direction ``w``, so one reverse sweep of
    ``sum(fn(*inputs) * w)`` checks every row of the Jacobian at once; the numeric side
    perturbs each input entry by ``±eps``.

    Parameters
    ----------
    fn : callable
        Maps the input tensors to one output tensor.
    inputs : sequence of Tensor
        The point to check at; only those with ``requires_grad`` are checked. They are
        copied to float64 and left untouched.
    eps : float
        The finite-difference step.
    atol, rtol : float
        Tolerances passed to :func:`numpy.allclose`.
    seed : int
        Seed of the projection direction ``w``.

    Returns
    -------
    GradcheckResult

    Raises
    ------
    TypeError
        ``fn`` is not callable or returns a non-tensor, an input is not a tensor, or a
        tolerance is not a number.
    ValueError
        No input requires a gradient, or a tolerance is out of range.

    Notes
    -----
    The central difference has truncation error ``O(eps^2)`` and rounding error
    ``O(u / eps)``; ``eps = 1e-6`` balances them in float64 (Griewank & Walther 2008,
    sec. 1.2).

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> nn.gradcheck(nn.tanh, [nn.Tensor([0.5, -1.0], requires_grad=True)]).passed
    True
    """
    if not callable(fn):
        raise TypeError("fn must be callable")
    if not inputs:
        raise ValueError("gradcheck needs at least one input")
    for t in inputs:
        if not isinstance(t, Tensor):
            raise TypeError(f"inputs must be Tensors, not {type(t).__name__}")
    _validation.positive(eps, "eps")
    _nonnegative(atol, "atol")
    _nonnegative(rtol, "rtol")
    _validation.seed(seed)
    xs = [Tensor(np.array(t.data, dtype=np.float64), requires_grad=t.requires_grad) for t in inputs]
    checked = [x for x in xs if x.requires_grad]
    if not checked:
        raise ValueError("no input requires a gradient")

    with _enable_grad():
        out = fn(*xs)
        if not isinstance(out, Tensor):
            raise TypeError(f"fn must return a Tensor, not {type(out).__name__}")
        w = np.random.default_rng(seed).standard_normal(out.shape)
        if out.requires_grad:
            (out * w).sum().backward()
    analytic = tuple(np.zeros_like(x.data) if x.grad is None else x.grad for x in checked)

    def projected() -> float:
        return float((fn(*xs).data * w).sum())

    numeric: list[Array] = []
    with no_grad():
        for x in checked:
            flat = x.data.reshape(-1)  # a view: x.data is a fresh contiguous copy
            estimate = np.zeros(flat.size)
            for i in range(flat.size):
                original = flat[i]
                flat[i] = original + eps
                plus = projected()
                flat[i] = original - eps
                minus = projected()
                flat[i] = original
                estimate[i] = (plus - minus) / (2 * eps)
            numeric.append(estimate.reshape(x.shape))

    errors = [np.abs(a - n) for a, n in zip(analytic, numeric, strict=True)]
    tiny = np.finfo(np.float64).tiny
    rel = [e / np.maximum(np.abs(n), tiny) for e, n in zip(errors, numeric, strict=True)]
    return GradcheckResult(
        passed=all(
            np.allclose(a, n, rtol=rtol, atol=atol) for a, n in zip(analytic, numeric, strict=True)
        ),
        max_abs_error=max(float(np.max(e, initial=0.0)) for e in errors),
        max_rel_error=max(float(np.max(r, initial=0.0)) for r in rel),
        analytic=analytic,
        numeric=tuple(numeric),
    )
