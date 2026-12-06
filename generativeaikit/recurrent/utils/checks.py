"""Shape checks shared by the NumPy sequence layers."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

FloatArray = npt.NDArray[np.float64]


def float_array(value: object, name: str, ndim: int) -> FloatArray:
    """Validate a finite real array of ``ndim`` dimensions and return it as float64.

    Raises
    ------
    TypeError
        Not an ndarray, or not a real dtype.
    ValueError
        Wrong ``ndim`` or a non-finite entry.
    """
    arr = _validation.array(value, name, ndim=ndim, kind="fiu")
    return np.asarray(arr, dtype=np.float64)


def qkv(q: object, k: object, v: object) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate ``(T, d_k)`` queries and keys and ``(T, d_v)`` values.

    Raises
    ------
    ValueError
        The shapes disagree.
    """
    Q = float_array(q, "q", 2)
    K = float_array(k, "k", 2)
    V = float_array(v, "v", 2)
    if Q.shape != K.shape:
        raise ValueError(f"q and k must have the same shape, not {Q.shape} and {K.shape}")
    if V.shape[0] != K.shape[0]:
        raise ValueError("v must have as many steps as k")
    return Q, K, V


def per_step(value: Any, name: str, T: int, low: float, high: float) -> FloatArray:
    """Broadcast a scalar or ``(T,)`` array to ``(T,)`` and check it lies in ``[low, high]``.

    Raises
    ------
    ValueError
        Wrong length or a value out of range.
    """
    if np.ndim(value) == 0:
        arr = np.full(T, float(value))
    else:
        arr = float_array(value, name, 1)
    if arr.shape != (T,):
        raise ValueError(f"{name} must be a scalar or have shape ({T},)")
    if not np.all((arr >= low) & (arr <= high)):
        raise ValueError(f"{name} must lie in [{low}, {high}]")
    return arr


def chunk_size(chunk: int) -> None:
    """Validate a chunk length of at least 1."""
    _validation.integer(chunk, "chunk", 1)
