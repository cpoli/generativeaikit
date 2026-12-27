"""Quantization: uniform grids, integer-only arithmetic, LLM.int8() and NF4.

A uniform ``b``-bit grid stores a real ``r`` as an integer code ``q`` with
``r = S (q - Z)`` (Jacob et al. 2018): the scale ``S`` is the step and the zero point ``Z``
is the code of the real 0. *Absmax* (symmetric) grids fix ``Z = 0`` and scale by the largest
magnitude; *zero-point* (asymmetric) grids spread ``2^b`` codes over ``[min, max]``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.efficiency.core.base import Int8Matmul, IntegerMatmul, Quantized

__all__ = [
    "NF4_OFFSET",
    "absmax_quantize",
    "integer_matmul",
    "llm_int8_matmul",
    "nf4_levels",
    "nf4_quantize",
    "normal_ppf",
    "quantize_multiplier",
    "quantize_to_levels",
    "zeropoint_quantize",
]

Array = npt.NDArray[Any]

NF4_OFFSET = 0.9677083
"""float: The outermost quantile of NF4, the mean of ``1 - 1/32`` and ``1 - 1/30``
(Dettmers et al. 2023, Appendix E)."""


def _bits(bits: int, maximum: int = 16) -> None:
    _validation.integer(bits, "bits", minimum=2)
    if bits > maximum:
        raise ValueError(f"bits must be at most {maximum}, not {bits}")


def _amax(x: Array, axis: int | None) -> Array:
    if axis is None:
        return np.asarray(np.max(np.abs(x)), dtype=np.float64)
    return np.max(np.abs(x), axis=axis, keepdims=True)


def absmax_quantize(x: Array, bits: int = 8, axis: int | None = None) -> Quantized:
    """Symmetric quantization: ``q = round(x / S)`` with ``S = max|x| / (2^(b-1) - 1)``.

    Parameters
    ----------
    x : numpy.ndarray
        Values to quantize.
    bits : int
        Bits per code, 2 to 16.
    axis : int, optional
        Reduce the maximum over this axis only, giving one scale per slice (per channel);
        by default one scale for the whole tensor.

    Returns
    -------
    Quantized
        Codes in ``[-(2^(b-1) - 1), 2^(b-1) - 1]``, with ``zero = 0``.

    References
    ----------
    Jacob et al., *Quantization and Training of Neural Networks for Efficient
    Integer-Arithmetic-Only Inference*, CVPR 2018; Dettmers et al., *LLM.int8()*, 2022.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.absmax_quantize(np.array([-1.0, 0.5, 2.0]), bits=8).q.tolist()
    [-64, 32, 127]
    """
    x = _validation.array(x, "x")
    _bits(bits)
    top = 2 ** (bits - 1) - 1
    amax = _amax(x, axis)
    scale = np.where(amax > 0, amax / top, 1.0)
    q = np.clip(np.round(x / scale), -top, top).astype(np.int64)
    return Quantized(q=q, scale=scale, zero=np.zeros_like(scale), bits=bits)


def zeropoint_quantize(x: Array, bits: int = 8, axis: int | None = None) -> Quantized:
    """Asymmetric quantization onto codes ``0 .. 2^b - 1`` covering ``[min, max]``.

    The range is widened to contain 0 so that the real zero (padding, ReLU outputs) is
    exactly representable, as Jacob et al. require.

    Parameters
    ----------
    x : numpy.ndarray
        Values to quantize.
    bits : int
        Bits per code, 2 to 16.
    axis : int, optional
        Reduce the range over this axis only (per channel).

    Returns
    -------
    Quantized
        ``r = S (q - Z)`` with integer ``Z``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> g = ef.zeropoint_quantize(np.array([0.0, 1.0, 2.55]), bits=8)
    >>> g.q.tolist(), int(g.zero)
    ([0, 100, 255], 0)
    """
    x = _validation.array(x, "x")
    _bits(bits)
    top = 2**bits - 1
    if axis is None:
        lo = np.asarray(min(float(x.min()), 0.0))
        hi = np.asarray(max(float(x.max()), 0.0))
    else:
        lo = np.minimum(np.min(x, axis=axis, keepdims=True), 0.0)
        hi = np.maximum(np.max(x, axis=axis, keepdims=True), 0.0)
    scale = np.where(hi > lo, (hi - lo) / top, 1.0)
    zero = np.clip(np.round(-lo / scale), 0, top)
    q = np.clip(np.round(x / scale) + zero, 0, top).astype(np.int64)
    return Quantized(q=q, scale=scale, zero=zero, bits=bits)


def quantize_multiplier(M: float) -> tuple[int, int]:
    """Write a positive real multiplier as ``M0 * 2^-shift`` with a 31-bit mantissa.

    Integer-only inference replaces the float rescale ``M = S1 S2 / S3`` by an ``int32``
    multiply and a rounding right shift (Jacob et al. 2018, Section 2.2).

    Parameters
    ----------
    M : float
        The multiplier, positive.

    Returns
    -------
    tuple of int
        ``(M0, shift)`` with ``2^30 <= M0 < 2^31``.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> ef.quantize_multiplier(0.75)
    (1610612736, 31)
    """
    _validation.positive(M, "M")
    mantissa, exponent = math.frexp(M)  # M = mantissa 2^exponent, mantissa in [0.5, 1)
    M0 = round(mantissa * 2**31)
    if M0 == 2**31:
        M0 //= 2
        exponent += 1
    return M0, 31 - exponent


def _rounding_shift(v: Array, shift: int) -> Array:
    """``round(v / 2^shift)`` in integers, halves rounded up."""
    if shift <= 0:
        return v << -shift
    out: Array = (v + (1 << (shift - 1))) >> shift
    return out


def integer_matmul(x: Array, W: Array, bits: int = 8) -> IntegerMatmul:
    """``x @ W`` with ``uint8`` inputs, ``int32`` accumulation and a fixed-point rescale.

    Both operands get one zero-point grid each. The product is
    ``q3 = Z3 + M sum_k (q1 - Z1)(q2 - Z2)`` with ``M = S1 S2 / S3`` applied as
    :func:`quantize_multiplier`, so no floating-point operation touches the codes.
    The output grid covers the range of the product, as a calibration pass would.

    Parameters
    ----------
    x : numpy.ndarray
        ``(N, in)`` activations.
    W : numpy.ndarray
        ``(in, out)`` weights.
    bits : int
        Bits of every operand and of the output, 2 to 8.

    Returns
    -------
    IntegerMatmul

    Raises
    ------
    ValueError
        The shapes do not chain.

    References
    ----------
    Jacob et al., CVPR 2018, equations (4) and (7).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> rng = np.random.default_rng(0)
    >>> x, W = rng.normal(size=(4, 8)), rng.normal(size=(8, 3))
    >>> r = ef.integer_matmul(x, W)
    >>> r.accumulator.dtype.name, bool(np.abs(r.dequantize() - x @ W).max() < 0.2)
    ('int32', True)
    """
    x = _validation.array(x, "x", ndim=2)
    W = _validation.array(W, "W", ndim=2)
    _bits(bits, maximum=8)
    if x.shape[1] != W.shape[0]:
        raise ValueError(f"cannot multiply {x.shape} by {W.shape}")
    a, b = zeropoint_quantize(x, bits), zeropoint_quantize(W, bits)
    acc64 = (a.q - a.zero.astype(np.int64)) @ (b.q - b.zero.astype(np.int64))
    acc = acc64.astype(np.int32)
    real = float(a.scale * b.scale) * acc64.astype(np.float64)
    out = zeropoint_quantize(real, bits)
    M0, shift = quantize_multiplier(float(a.scale * b.scale / out.scale))
    zero = int(out.zero)
    q = np.clip(zero + _rounding_shift(acc.astype(np.int64) * M0, shift), 0, 2**bits - 1)
    return IntegerMatmul(
        q=q, scale=float(out.scale), zero=zero, accumulator=acc, multiplier=M0, shift=shift
    )


def _vectorwise_int8(x: Array, W: Array) -> Array:
    """Row-wise absmax int8 ``x`` times column-wise absmax int8 ``W``, int32 accumulation."""
    a = absmax_quantize(x, 8, axis=1)
    b = absmax_quantize(W, 8, axis=0)
    acc = (a.q.astype(np.int32) @ b.q.astype(np.int32)).astype(np.float64)
    return np.asarray(acc * a.scale * b.scale, dtype=np.float64)


def llm_int8_matmul(x: Array, W: Array, threshold: float = 6.0) -> Int8Matmul:
    """LLM.int8(): vector-wise int8 for ordinary features, float for outlier features.

    An input feature is an outlier when any of its values reaches ``threshold`` in
    magnitude. Those columns of ``x`` and rows of ``W`` are multiplied in floating point;
    the rest use one absmax scale per row of ``x`` and per column of ``W``:

    ``X W = X_O W_O + diag(s_x) (Q(X_R) Q(W_R)) diag(s_w)``.

    Parameters
    ----------
    x : numpy.ndarray
        ``(N, in)`` activations.
    W : numpy.ndarray
        ``(in, out)`` weights.
    threshold : float
        Outlier magnitude, 6 in the paper; ``inf`` gives plain vector-wise int8.

    Returns
    -------
    Int8Matmul

    Raises
    ------
    ValueError
        The shapes do not chain.

    References
    ----------
    Dettmers, Lewis, Belkada and Zettlemoyer, *LLM.int8(): 8-bit Matrix Multiplication
    for Transformers at Scale*, NeurIPS 2022.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> x = np.array([[0.1, 20.0], [0.2, -15.0]])
    >>> ef.llm_int8_matmul(x, np.eye(2)).outliers.tolist()
    [1]
    """
    x = _validation.array(x, "x", ndim=2)
    W = _validation.array(W, "W", ndim=2)
    if not threshold > 0:
        raise ValueError(f"threshold must be positive, not {threshold}")
    if x.shape[1] != W.shape[0]:
        raise ValueError(f"cannot multiply {x.shape} by {W.shape}")
    outlier = np.any(np.abs(x) >= threshold, axis=0)
    out = x[:, outlier] @ W[outlier]
    if (~outlier).any():
        out = out + _vectorwise_int8(x[:, ~outlier], W[~outlier])
    return Int8Matmul(out=out, outliers=np.flatnonzero(outlier))


def normal_ppf(p: float) -> float:
    """The standard normal quantile, by bisection on :func:`math.erf` to machine precision.

    Parameters
    ----------
    p : float
        A probability strictly between 0 and 1.

    Returns
    -------
    float

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> round(ef.normal_ppf(0.975), 6)
    1.959964
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), not {p}")
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def nf4_levels(offset: float = NF4_OFFSET) -> Array:
    """The 16 NormalFloat4 levels: normal quantiles with an exact zero, scaled to [-1, 1].

    Eight positive quantiles of ``linspace(offset, 0.5, 9)``, seven negative ones of
    ``linspace(offset, 0.5, 8)``, and 0: an asymmetric split so that 0 has a code.
    Each level holds the same mass of ``N(0, 1)``, which makes NF4 information-
    theoretically optimal for normally distributed weights.

    Parameters
    ----------
    offset : float
        The outermost quantile, in (0.5, 1).

    Returns
    -------
    numpy.ndarray
        16 increasing levels from -1 to 1.

    References
    ----------
    Dettmers, Pagnoni, Holtzman and Zettlemoyer, *QLoRA: Efficient Finetuning of
    Quantized LLMs*, NeurIPS 2023, Section 3 and Appendix E.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> levels = ef.nf4_levels()
    >>> levels.size, float(levels[0]), float(levels[7]), round(float(levels[8]), 4)
    (16, -1.0, 0.0, 0.0796)
    """
    if not 0.5 < offset < 1.0:
        raise ValueError(f"offset must be in (0.5, 1), not {offset}")
    pos = [normal_ppf(p) for p in np.linspace(offset, 0.5, 9)[:-1]]
    neg = [-normal_ppf(p) for p in np.linspace(offset, 0.5, 8)[:-1]]
    v = np.sort(np.array([*pos, 0.0, *neg]))
    return np.asarray(v / np.max(np.abs(v)), dtype=np.float64)


def quantize_to_levels(x: Array, levels: Array, block: int = 64) -> Quantized:
    """Blockwise absmax quantization onto a codebook in [-1, 1].

    ``x`` is flattened and cut into blocks of ``block`` values (the last may be short);
    each block is divided by its absmax and every value goes to the nearest level.

    Parameters
    ----------
    x : numpy.ndarray
        Values to quantize.
    levels : numpy.ndarray
        Increasing codebook in [-1, 1] containing -1 and 1.
    block : int
        Values per absmax scale, 64 in QLoRA.

    Returns
    -------
    Quantized
        Codes index ``levels``; ``scale`` is broadcast to the shape of ``x``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> g = ef.quantize_to_levels(np.array([-2.0, 0.1, 2.0]), np.array([-1.0, 0.0, 1.0]))
    >>> g.q.tolist(), g.dequantize().tolist()
    ([0, 1, 2], [-2.0, 0.0, 2.0])
    """
    x = _validation.array(x, "x")
    levels = _validation.array(levels, "levels", ndim=1)
    _validation.integer(block, "block", minimum=1)
    if levels.size < 2 or np.any(np.diff(levels) <= 0) or levels[0] != -1 or levels[-1] != 1:
        raise ValueError("levels must increase from -1 to 1")
    flat = x.reshape(-1)
    scale = np.empty_like(flat, dtype=np.float64)
    for start in range(0, flat.size, block):
        amax = np.max(np.abs(flat[start : start + block]))
        scale[start : start + block] = amax if amax > 0 else 1.0
    mids = 0.5 * (levels[1:] + levels[:-1])
    q = np.searchsorted(mids, flat / scale).astype(np.int64)
    bits = math.ceil(math.log2(levels.size))
    return Quantized(
        q=q.reshape(x.shape),
        scale=scale.reshape(x.shape),
        zero=np.zeros(1),
        bits=bits,
        levels=levels.copy(),
    )


def nf4_quantize(x: Array, block: int = 64) -> Quantized:
    """NF4: :func:`quantize_to_levels` with :func:`nf4_levels`.

    Parameters
    ----------
    x : numpy.ndarray
        Values to quantize, typically a weight matrix.
    block : int
        Values per absmax scale.

    Returns
    -------
    Quantized

    References
    ----------
    Dettmers et al., *QLoRA*, NeurIPS 2023.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.nf4_quantize(np.array([1.0, -1.0, 0.0])).q.tolist()
    [15, 0, 7]
    """
    return quantize_to_levels(x, nf4_levels(), block)
