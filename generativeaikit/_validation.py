"""Argument validation shared by every generativeaikit subpackage."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def integer(value: int, name: str, minimum: int = 0) -> None:
    """Validate an integer with an inclusive lower bound.

    Raises
    ------
    TypeError
        ``value`` is not an ``int``. Booleans are rejected even though
        ``bool`` subclasses ``int``: ``True`` as a key or an amount is a bug.
    ValueError
        ``value`` is below ``minimum``.
    """
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def seed(value: int) -> None:
    """Validate a simulation seed: any integer, but not a bool, float, or string.

    ``np.random.default_rng`` also accepts arrays, ``SeedSequence`` objects
    and ``None``; only a plain integer keeps every result reproducible and
    recordable.
    """
    if type(value) is not int:
        raise TypeError(f"seed must be an integer, not {type(value).__name__}")


def probability(value: float, name: str) -> None:
    """Validate a real number in [0, 1]; booleans are rejected like in :func:`integer`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number in [0, 1]")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")


def positive(value: float, name: str) -> None:
    """Validate a finite real number greater than zero, such as a delay or an interval."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive real number")
    if not 0 < value < float("inf"):
        raise ValueError(f"{name} must be positive and finite")


def array(
    value: object,
    name: str,
    *,
    ndim: int | None = None,
    shape: tuple[int | None, ...] | None = None,
    kind: str | None = None,
    finite: bool = True,
) -> npt.NDArray[Any]:
    """Validate a NumPy array and return it unchanged.

    Parameters
    ----------
    value
        The candidate array. Lists and scalars are rejected: callers convert
        explicitly, so dtype and copying stay visible.
    name
        The argument name used in error messages.
    ndim
        Required number of dimensions, if any.
    shape
        Required shape; ``None`` entries match any length. Implies ``ndim``.
    kind
        Allowed dtype kind characters, for example ``"f"`` (float),
        ``"iu"`` (integers) or ``"b"`` (bool).
    finite
        Reject NaN and infinite entries in float and complex arrays.

    Returns
    -------
    numpy.ndarray
        ``value`` itself.

    Raises
    ------
    TypeError
        ``value`` is not an ``ndarray`` or its dtype kind is not allowed.
    ValueError
        Wrong ``ndim`` or ``shape``, or a non-finite entry.

    Examples
    --------
    >>> import numpy as np
    >>> array(np.zeros((2, 3)), "x", shape=(None, 3), kind="f").shape
    (2, 3)
    """
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, not {type(value).__name__}")
    if shape is not None:
        if ndim is not None and ndim != len(shape):
            raise ValueError(f"ndim={ndim} contradicts shape={shape}")
        ndim = len(shape)
    if ndim is not None and value.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, not {value.ndim}")
    if shape is not None:
        for axis, (got, want) in enumerate(zip(value.shape, shape, strict=True)):
            if want is not None and got != want:
                raise ValueError(f"{name} must have shape {shape}, not {value.shape} (axis {axis})")
    if kind is not None and value.dtype.kind not in kind:
        raise TypeError(f"{name} must have dtype kind in {kind!r}, not {value.dtype}")
    if finite and value.dtype.kind in "fc" and not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value
