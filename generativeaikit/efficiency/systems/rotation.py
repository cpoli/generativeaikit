"""Taming outliers before quantizing: SmoothQuant's rescaling and QuIP's rotations.

One scale per tensor or per token is set by the largest entry, so a few large features leave
the others with few codes. Both methods replace ``x W`` by ``(x T)(T^-1 W)``, the same
product in floating point, with a ``T`` that makes the two factors easier to quantize:
a diagonal matrix for SmoothQuant, an orthogonal one for QuIP and QuaRot.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.efficiency.systems.quantization import absmax_quantize

__all__ = ["hadamard", "incoherence", "quantized_matmul", "random_rotation", "smooth_scales"]

Array = npt.NDArray[Any]


def smooth_scales(x_max: Array, W: Array, alpha: float = 0.5) -> Array:
    """SmoothQuant's scales ``s_j = max|x_j|^alpha / max|W_j|^(1 - alpha)``.

    Dividing input feature ``j`` by ``s_j`` and multiplying row ``j`` of ``W`` by it leaves
    the product unchanged. At ``alpha = 1`` all the features get the same range; at
    ``alpha = 0`` all the weight rows do; ``alpha = 0.5`` gives both the same range.

    Parameters
    ----------
    x_max : numpy.ndarray
        ``(in,)`` largest magnitude of each input feature on calibration data.
    W : numpy.ndarray
        ``(in, out)`` weights.
    alpha : float
        How much of the difficulty moves to the weights, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        ``(in,)`` positive scales; 1 for a feature or a weight row that is all zero.

    Raises
    ------
    ValueError
        The shapes do not match or ``alpha`` is outside ``[0, 1]``.

    References
    ----------
    Xiao, Lin, Seznec, Wu, Demouth and Han, *SmoothQuant: Accurate and Efficient
    Post-Training Quantization for Large Language Models*, ICML 2023.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.smooth_scales(np.array([16.0, 1.0]), np.array([[1.0], [1.0]])).tolist()
    [4.0, 1.0]
    """
    x_max = _validation.array(x_max, "x_max", ndim=1)
    W = _validation.array(W, "W", ndim=2)
    if x_max.shape[0] != W.shape[0]:
        raise ValueError(f"{x_max.shape[0]} features do not match weights {W.shape}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], not {alpha}")
    a, w = np.abs(x_max), np.max(np.abs(W), axis=1)
    ok = (a > 0) & (w > 0)
    a, w = np.where(ok, a, 1.0), np.where(ok, w, 1.0)
    return np.asarray(a**alpha / w ** (1.0 - alpha), dtype=np.float64)


def hadamard(n: int) -> Array:
    """The orthogonal Hadamard matrix of order ``n``, with entries ``+-1 / sqrt(n)``.

    Sylvester's construction ``H_2n = [[H_n, H_n], [H_n, -H_n]] / sqrt(2)``. A vector with
    one nonzero entry becomes a vector whose entries all have the same magnitude.

    Parameters
    ----------
    n : int
        A power of two.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` symmetric orthogonal matrix.

    Raises
    ------
    ValueError
        ``n`` is not a power of two.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> (2 * ef.hadamard(4)[1]).tolist()
    [1.0, -1.0, 1.0, -1.0]
    """
    _validation.integer(n, "n", minimum=1)
    if n & (n - 1):
        raise ValueError(f"n must be a power of two, not {n}")
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return np.asarray(H / math.sqrt(n), dtype=np.float64)


def random_rotation(n: int, seed: int = 0) -> Array:
    """A random orthogonal matrix that spreads any fixed vector over all the coordinates.

    For a power of two it is a Hadamard matrix with random row signs, as in QuaRot, which
    a fast transform applies in ``n log n`` additions. For other sizes it is the orthogonal
    factor of a Gaussian matrix.

    Parameters
    ----------
    n : int
        Size of the matrix.
    seed : int
        Seed of the signs or of the Gaussian matrix.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` orthogonal matrix ``U``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> U = ef.random_rotation(6)
    >>> bool(np.allclose(U @ U.T, np.eye(6)))
    True
    """
    _validation.integer(n, "n", minimum=1)
    rng = np.random.default_rng(seed)
    if n & (n - 1) == 0:
        return np.asarray(rng.choice([-1.0, 1.0], size=(n, 1)) * hadamard(n))
    Q, R = np.linalg.qr(rng.normal(size=(n, n)))
    return np.asarray(Q * np.sign(np.diag(R)), dtype=np.float64)


def incoherence(A: Array) -> float:
    """``mu = max|A| sqrt(size) / ||A||_F``, the largest entry over the root mean square.

    1 when all the entries have the same magnitude, ``sqrt(size)`` when only one is nonzero.
    The step of an absmax grid is proportional to it.

    Parameters
    ----------
    A : numpy.ndarray
        Weights or activations of any shape.

    Returns
    -------
    float
        At least 1.

    Raises
    ------
    ValueError
        ``A`` is all zero.

    References
    ----------
    Chee, Cai, Kuleshov and De Sa, *QuIP: 2-Bit Quantization of Large Language Models With
    Guarantees*, NeurIPS 2023, which defines it for weight matrices.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.incoherence(np.array([0.0, 0.0, 3.0, 0.0])), ef.incoherence(np.ones(4))
    (2.0, 1.0)
    """
    A = _validation.array(A, "A")
    rms = float(np.sqrt(np.mean(A**2)))
    if rms == 0.0:
        raise ValueError("A is all zero")
    return float(np.max(np.abs(A))) / rms


def quantized_matmul(
    x: Array,
    W: Array,
    bits: int = 8,
    scales: Array | None = None,
    rotation: Array | None = None,
    per_token: bool = False,
) -> Array:
    """``x W`` with both factors rounded, after an optional rescaling or rotation.

    Computes ``Q(x / s U) Q(U^T s W)``, which is ``x W`` when nothing is rounded.

    Parameters
    ----------
    x : numpy.ndarray
        ``(N, in)`` activations.
    W : numpy.ndarray
        ``(in, out)`` weights, quantized with one absmax scale per column.
    bits : int
        Bits of both factors, 2 to 16.
    scales : numpy.ndarray, optional
        ``(in,)`` scales ``s`` from :func:`smooth_scales`.
    rotation : numpy.ndarray, optional
        ``(in, in)`` orthogonal ``U`` from :func:`random_rotation`.
    per_token : bool
        One activation scale per row of ``x``; by default one for the whole of ``x``.

    Returns
    -------
    numpy.ndarray
        ``(N, out)`` approximate product.

    Raises
    ------
    ValueError
        The shapes do not chain.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> x, W = np.array([[100.0, 0.3, 0.4, 0.2]]), np.array([[0.1], [1.0], [1.0], [1.0]])
    >>> exact = (x @ W).item()
    >>> plain = ef.quantized_matmul(x, W).item()
    >>> s = ef.smooth_scales(np.abs(x[0]), W, alpha=1.0)
    >>> smooth = ef.quantized_matmul(x, W, scales=s).item()
    >>> abs(smooth - exact) < abs(plain - exact)
    True
    """
    x = _validation.array(x, "x", ndim=2)
    W = _validation.array(W, "W", ndim=2)
    if x.shape[1] != W.shape[0]:
        raise ValueError(f"cannot multiply {x.shape} by {W.shape}")
    if scales is not None:
        scales = _validation.array(scales, "scales", shape=(W.shape[0],))
        x, W = x / scales, W * scales[:, None]
    if rotation is not None:
        rotation = _validation.array(rotation, "rotation", shape=(W.shape[0], W.shape[0]))
        x, W = x @ rotation, rotation.T @ W
    xq = absmax_quantize(x, bits, axis=1 if per_token else None).dequantize()
    return np.asarray(xq @ absmax_quantize(W, bits, axis=0).dequantize(), dtype=np.float64)
