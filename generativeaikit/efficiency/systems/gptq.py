"""Post-training weight quantization of one layer: round to nearest, GPTQ and AWQ.

Every method here quantizes a weight ``W`` of shape ``(in, out)`` (the layer computes
``x @ W``) on a per-output-channel zero-point grid, and is judged by the layer-wise error
on calibration inputs ``X`` of shape ``(N, in)``:

``E(W_hat) = ||X W - X W_hat||_F^2 = tr((W - W_hat)^T X^T X (W - W_hat))``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.efficiency.core.base import AWQResult, CompressedLayer
from generativeaikit.efficiency.systems.quantization import zeropoint_quantize

__all__ = [
    "awq_quantize",
    "gptq_quantize",
    "inverse_hessian",
    "layer_error",
    "rtn_quantize",
]

Array = npt.NDArray[Any]


def _layer(W: Array, X: Array) -> tuple[Array, Array]:
    W = _validation.array(W, "W", ndim=2)
    X = _validation.array(X, "X", ndim=2)
    if X.shape[1] != W.shape[0]:
        raise ValueError(f"X has {X.shape[1]} features but W has {W.shape[0]} inputs")
    return W, X


def layer_error(W: Array, W_hat: Array, X: Array) -> float:
    """The layer-wise reconstruction error ``||X W - X W_hat||_F^2``.

    Parameters
    ----------
    W, W_hat : numpy.ndarray
        Original and compressed ``(in, out)`` weights.
    X : numpy.ndarray
        ``(N, in)`` calibration inputs.

    Returns
    -------
    float

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> ef.layer_error(np.eye(2), np.zeros((2, 2)), np.eye(2))
    2.0
    """
    return float(np.sum((X @ (W - W_hat)) ** 2))


def rtn_quantize(W: Array, X: Array, bits: int = 4) -> CompressedLayer:
    """Round to nearest on a zero-point grid with one scale per output channel.

    Parameters
    ----------
    W : numpy.ndarray
        ``(in, out)`` weights.
    X : numpy.ndarray
        ``(N, in)`` calibration inputs, used only to report the error.
    bits : int
        Bits per weight.

    Returns
    -------
    CompressedLayer

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> W = np.array([[0.0, -1.0], [3.0, 2.0]])
    >>> ef.rtn_quantize(W, np.eye(2), bits=2).weight.tolist()
    [[0.0, -1.0], [3.0, 2.0]]
    """
    W, X = _layer(W, X)
    W_hat = zeropoint_quantize(W, bits, axis=0).dequantize()
    return CompressedLayer(weight=W_hat, error=layer_error(W, W_hat, X))


def inverse_hessian(X: Array, damp: float = 0.01) -> tuple[Array, Array]:
    """The upper Cholesky factor of ``H^-1`` for the layer Hessian ``H = 2 X^T X``.

    ``damp`` times the mean diagonal is added to ``H`` for numerical stability; inputs
    that never fire (``H_ii = 0``) get ``H_ii = 1`` and are flagged as dead.

    Parameters
    ----------
    X : numpy.ndarray
        ``(N, in)`` calibration inputs.
    damp : float
        Relative dampening, at least 0.

    Returns
    -------
    tuple of numpy.ndarray
        ``(U, dead)`` with ``H^-1 = U^T U``, ``U`` upper triangular.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> U, dead = ef.inverse_hessian(np.eye(2), damp=0.0)
    >>> U.round(4).tolist(), dead.tolist()
    ([[0.7071, 0.0], [0.0, 0.7071]], [False, False])
    """
    X = _validation.array(X, "X", ndim=2)
    if damp < 0:
        raise ValueError(f"damp must be at least 0, not {damp}")
    H = 2.0 * X.T @ X
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    H += damp * np.mean(np.diag(H)) * np.eye(H.shape[0])
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    return U, dead


def gptq_quantize(W: Array, X: Array, bits: int = 4, damp: float = 0.01) -> CompressedLayer:
    """GPTQ: quantize the input rows of ``W`` one at a time, pushing each error forward.

    Row ``i`` is rounded on the grid fixed from the original weights, and its error is
    spread over the not-yet-quantized rows with the Optimal Brain Surgeon update
    (Hassibi and Stork 1993), read off the Cholesky factor ``U`` of ``H^-1``:

    ``e = (w_i - q_i) / U_ii``,  ``W_(i+1:) <- W_(i+1:) - U_(i, i+1:)^T e``.

    Parameters
    ----------
    W : numpy.ndarray
        ``(in, out)`` weights.
    X : numpy.ndarray
        ``(N, in)`` calibration inputs.
    bits : int
        Bits per weight.
    damp : float
        Relative Hessian dampening, 0.01 in the paper.

    Returns
    -------
    CompressedLayer

    References
    ----------
    Frantar, Ashkboos, Hoefler and Alistarh, *GPTQ: Accurate Post-Training Quantization
    for Generative Pre-trained Transformers*, ICLR 2023 (arXiv 2022), Algorithm 1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(256, 16)) @ rng.normal(size=(16, 16))
    >>> W = rng.normal(size=(16, 8))
    >>> bool(ef.gptq_quantize(W, X, 3).error < ef.rtn_quantize(W, X, 3).error)
    True
    """
    W, X = _layer(W, X)
    grid = zeropoint_quantize(W, bits, axis=0)
    top = 2**bits - 1
    U, dead = inverse_hessian(X, damp)
    work = W.copy()
    work[dead] = 0.0
    out = np.empty_like(work)
    for i in range(work.shape[0]):
        w = work[i]
        scale, zero = grid.scale[0], grid.zero[0]
        q = (np.clip(np.round(w / scale) + zero, 0, top) - zero) * scale
        out[i] = q
        err = (w - q) / U[i, i]
        work[i + 1 :] -= np.outer(U[i, i + 1 :], err)
    return CompressedLayer(weight=out, error=layer_error(W, out, X))


def awq_quantize(W: Array, X: Array, bits: int = 4, grid: int = 20) -> AWQResult:
    """AWQ: scale salient input channels up before rounding, and the activations down.

    Channels with large activations matter most. With ``s = mean_n |X_n|^alpha``
    (normalized to geometric mean 1) the layer computes ``(X / s) Q(diag(s) W)``;
    ``alpha`` is grid-searched on the calibration error. ``alpha = 0`` is round to
    nearest.

    Parameters
    ----------
    W : numpy.ndarray
        ``(in, out)`` weights.
    X : numpy.ndarray
        ``(N, in)`` calibration inputs.
    bits : int
        Bits per weight.
    grid : int
        Number of steps in ``alpha in [0, 1]``; ``grid + 1`` values are tried.

    Returns
    -------
    AWQResult

    References
    ----------
    Lin, Tang, Tang, Yang, Dang, Gan and Han, *AWQ: Activation-aware Weight Quantization
    for LLM Compression and Acceleration*, MLSys 2024 (arXiv 2023), Section 3.2.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import efficiency as ef
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(64, 8)) * np.array([10.0] + [1.0] * 7)
    >>> r = ef.awq_quantize(rng.normal(size=(8, 4)), X, bits=3)
    >>> bool(r.error <= r.errors[0]), bool(r.alpha > 0)
    (True, True)
    """
    W, X = _layer(W, X)
    _validation.integer(grid, "grid", minimum=1)
    mean = np.mean(np.abs(X), axis=0)
    mean = np.where(mean > 0, mean, np.min(mean[mean > 0], initial=1.0))
    alphas = np.linspace(0.0, 1.0, grid + 1)
    errors = np.empty_like(alphas)
    fits = []
    for i, a in enumerate(alphas):
        s = mean**a
        s = s / np.exp(np.mean(np.log(s)))
        W_hat = zeropoint_quantize(W * s[:, None], bits, axis=0).dequantize() / s[:, None]
        errors[i] = layer_error(W, W_hat, X)
        fits.append((s, W_hat))
    best = int(np.argmin(errors))
    s, W_hat = fits[best]
    return AWQResult(
        weight=W_hat, alpha=float(alphas[best]), scales=s, alphas=alphas, errors=errors
    )
