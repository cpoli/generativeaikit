"""Helpers for :mod:`generativeaikit.neural`."""

from __future__ import annotations

import math
import os
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["as_rng", "recycled_empty", "threaded_slices", "threaded_ufunc"]

_THREADS = max(1, min(4, os.cpu_count() or 1))
_MIN_SIZE = 1 << 16
_POOL: ThreadPoolExecutor | None = None

_RECYCLE_MIN = 1 << 20  # bytes; smaller arrays are cheap to allocate
_RECYCLE_CAP = 1 << 28  # bytes of idle memory kept
_IDLE: dict[int, list[bytearray]] = {}
_idle_bytes = 0
_IDLE_LOCK = threading.RLock()  # reentrant: a garbage collection inside may release a buffer


def as_rng(rng: np.random.Generator | int = DEFAULT_SEED) -> np.random.Generator:
    """Return ``rng`` itself, or a fresh ``default_rng`` when given an integer seed.

    Raises
    ------
    TypeError
        ``rng`` is neither a :class:`numpy.random.Generator` nor an integer.

    Examples
    --------
    >>> from generativeaikit.neural.utils import as_rng
    >>> bool(as_rng(1).random() == as_rng(1).random())
    True
    """
    if isinstance(rng, np.random.Generator):
        return rng
    _validation.seed(rng)
    return np.random.default_rng(rng)


def _release(memory: bytearray) -> None:
    """Keep ``memory`` for the next :func:`recycled_empty` of its size."""
    global _idle_bytes
    with _IDLE_LOCK:
        if _idle_bytes + len(memory) > _RECYCLE_CAP:  # sizes no longer in use: start afresh
            _IDLE.clear()
            _idle_bytes = 0
        if len(memory) <= _RECYCLE_CAP:
            _IDLE.setdefault(len(memory), []).append(memory)
            _idle_bytes += len(memory)


def recycled_empty(shape: tuple[int, ...], dtype: npt.DTypeLike = np.float64) -> np.ndarray:
    """An uninitialised C-contiguous array, like ``np.empty``, that reuses freed memory.

    A training step allocates the same few-megabyte arrays every time. The operating
    system maps fresh pages for each one, which on macOS costs more than the matrix
    product that fills them. Here the memory of an array returns to a pool once the array
    and every view of it are gone, and the next request for that size takes it over.
    Arrays under 1 MiB come from ``np.empty``; at most 256 MiB is kept idle.

    Notes
    -----
    The array is built directly on a ``bytearray``. NumPy points the ``base`` of a view at
    the last *array* in the chain, so every view then holds this array, and its finalizer
    cannot run while one is left. ``np.frombuffer(...).reshape(...)`` would not do: its
    views hold the hidden flat array instead.

    Examples
    --------
    >>> from generativeaikit.neural.utils import recycled_empty
    >>> recycled_empty((512, 512)).shape
    (512, 512)
    """
    global _idle_bytes
    dt = np.dtype(dtype)
    nbytes = math.prod(shape) * dt.itemsize
    if nbytes < _RECYCLE_MIN:
        return np.empty(shape, dt)
    with _IDLE_LOCK:
        idle = _IDLE.get(nbytes)
        memory = idle.pop() if idle else None
        if memory is not None:
            _idle_bytes -= nbytes
    if memory is None:
        memory = bytearray(nbytes)
    out: np.ndarray = np.ndarray(shape, dt, buffer=memory)
    weakref.finalize(out, _release, memory).atexit = False
    return out


def threaded_slices(fn: Callable[[slice], Any], n: int, work: int) -> None:
    """Call ``fn(rows)`` on a few contiguous slices that together cover ``range(n)``.

    ``fn`` must write disjoint outputs for disjoint rows; NumPy releases the GIL inside
    its loops and matrix products, so the slices run in parallel. Each row is computed by
    the same NumPy calls whatever the split, so results are bit-identical to one call
    ``fn(slice(0, n))``, which is what runs when ``work`` (the number of elements
    touched) is under 65,536 or only one thread is available.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.utils import threaded_slices
    >>> x, out = np.arange(10.0), np.empty(10)
    >>> threaded_slices(lambda rows: np.square(x[rows], out=out[rows]), 10, work=10)
    >>> out[-1]
    np.float64(81.0)
    """
    global _POOL
    if work < _MIN_SIZE or _THREADS == 1 or n < 2:
        fn(slice(0, n))
        return
    if _POOL is None:
        _POOL = ThreadPoolExecutor(_THREADS, thread_name_prefix="generativeaikit")
    k = -(-n // _THREADS)
    list(_POOL.map(fn, [slice(i, i + k) for i in range(0, n, k)]))


def threaded_ufunc(
    fn: Callable[..., Any], x: np.ndarray, out: np.ndarray | None = None
) -> np.ndarray:
    """Apply the elementwise ufunc ``fn`` (``np.exp``, ``np.tanh``) to ``x`` on a few threads.

    NumPy releases the GIL inside ufunc loops, so splitting a large array into
    contiguous chunks runs the transcendental functions, which dominate the engine's
    elementwise time, in parallel. Each element is computed by the same scalar loop
    whatever the split, so the result is bit-identical to ``fn(x)``. Arrays under 65,536
    entries, or that are not C-contiguous, are passed straight to ``fn``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.utils import threaded_ufunc
    >>> x = np.linspace(-3, 3, 200_000)
    >>> bool((threaded_ufunc(np.exp, x) == np.exp(x)).all())
    True
    """
    if out is None:
        out = np.empty_like(x)
    if not (x.flags.c_contiguous and out.flags.c_contiguous):
        return fn(x, out=out)  # type: ignore[no-any-return]
    flat_x, flat_out = x.reshape(-1), out.reshape(-1)
    threaded_slices(lambda c: fn(flat_x[c], out=flat_out[c]), x.size, x.size)
    return out
