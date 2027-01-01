"""Structured state space models: HiPPO memory and the S4 recurrence-convolution duality.

A linear time-invariant SSM :math:`h_k = \\bar A h_{k-1} + \\bar B u_k`, :math:`y_k = C h_k`
unrolls into a causal convolution with kernel
:math:`\\bar K = (C\\bar B, C\\bar A\\bar B, C\\bar A^2\\bar B, \\dots)` (Gu, Goel and Ré, 2022).
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre

from generativeaikit import _validation
from generativeaikit.recurrent.core.base import ScanResult
from generativeaikit.recurrent.utils.checks import FloatArray, float_array

__all__ = [
    "discretize_bilinear",
    "discretize_zoh_diagonal",
    "hippo_legs",
    "hippo_project",
    "legendre_reconstruct",
    "ssm_convolution",
    "ssm_kernel",
    "ssm_recurrent",
]


def hippo_legs(N: int) -> tuple[FloatArray, FloatArray]:
    """The HiPPO-LegS matrices (Gu, Dao, Ermon, Rudra and Ré, 2020, eq. 2).

    :math:`A_{nk} = -\\sqrt{(2n+1)(2k+1)}` for :math:`n > k`, :math:`-(n+1)` for
    :math:`n = k`, 0 above the diagonal, and :math:`B_n = \\sqrt{2n+1}`. Under
    :math:`\\dot c = \\tfrac1t (A c + B f)` the state :math:`c(t)` holds the Legendre
    coefficients of the whole history :math:`f|_{[0, t]}`.

    Parameters
    ----------
    N
        State size, the number of Legendre coefficients.

    Returns
    -------
    tuple of numpy.ndarray
        ``A`` of shape ``(N, N)`` and ``B`` of shape ``(N,)``.

    Examples
    --------
    >>> A, B = hippo_legs(2)
    >>> (A.round(3) + 0.0).tolist(), B.round(3).tolist()
    ([[-1.0, 0.0], [-1.732, -2.0]], [1.0, 1.732])
    """
    _validation.integer(N, "N", 1)
    r = np.sqrt(2.0 * np.arange(N) + 1.0)
    A = -np.tril(np.outer(r, r), -1) - np.diag(np.arange(N) + 1.0)
    return A, r.copy()


def hippo_project(f: FloatArray, N: int) -> FloatArray:
    """Run HiPPO-LegS online over samples ``f``, keeping ``N`` Legendre coefficients.

    The first sample sets :math:`c_0 = f_0 e_0`; each later sample is a bilinear step of
    :math:`\\dot c = \\tfrac1t (A c + B f)` with step :math:`1/(k+1)`. A constant signal is
    a fixed point, since :math:`A e_0 = -B`.

    Parameters
    ----------
    f
        ``(T,)`` samples of the signal, evenly spaced.
    N
        Number of coefficients to keep.

    Returns
    -------
    numpy.ndarray
        ``(T, N)`` coefficients after each sample.
    """
    F = float_array(f, "f", 1)
    A, B = hippo_legs(N)
    I = np.eye(N)
    c = np.zeros(N)
    c[0] = F[0]
    out = np.empty((F.size, N))
    out[0] = c
    for k in range(1, F.size):
        h = 1.0 / (k + 1)
        c = np.linalg.solve(I - 0.5 * h * A, (I + 0.5 * h * A) @ c + h * B * F[k])
        out[k] = c
    return out


def legendre_reconstruct(c: FloatArray, x: FloatArray) -> FloatArray:
    """Evaluate :math:`\\sum_n c_n \\sqrt{2n+1}\\, P_n(2x - 1)` at ``x`` in ``[0, 1]``.

    Parameters
    ----------
    c
        ``(N,)`` coefficients, for example one row of :func:`hippo_project`.
    x
        ``(M,)`` positions in the history, 0 for its start and 1 for the latest sample.

    Returns
    -------
    numpy.ndarray
        ``(M,)`` values of the reconstructed signal.

    Examples
    --------
    >>> legendre_reconstruct(np.array([2.0, 0.0]), np.array([0.0, 1.0])).tolist()
    [2.0, 2.0]
    """
    cv = float_array(c, "c", 1)
    xv = float_array(x, "x", 1)
    scaled = cv * np.sqrt(2.0 * np.arange(cv.size) + 1.0)
    return np.asarray(legendre.legval(2.0 * xv - 1.0, scaled), dtype=np.float64)


def discretize_bilinear(A: FloatArray, B: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
    """Bilinear (Tustin) discretization used by S4.

    :math:`\\bar A = (I - \\tfrac{\\Delta}{2}A)^{-1}(I + \\tfrac{\\Delta}{2}A)`,
    :math:`\\bar B = (I - \\tfrac{\\Delta}{2}A)^{-1}\\Delta B` (Gu, Goel and Ré, 2022, eq. 3).

    Parameters
    ----------
    A
        ``(N, N)`` continuous-time state matrix.
    B
        ``(N,)`` continuous-time input vector.
    dt
        Step size :math:`\\Delta`, positive, in the time unit of ``A``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(N, N)`` :math:`\\bar A` and ``(N,)`` :math:`\\bar B`.
    """
    Am = float_array(A, "A", 2)
    Bv = float_array(B, "B", 1)
    _validation.positive(dt, "dt")
    I = np.eye(Am.shape[0])
    left = I - 0.5 * dt * Am
    return np.linalg.solve(left, I + 0.5 * dt * Am), np.linalg.solve(left, dt * Bv)


def discretize_zoh_diagonal(
    a: FloatArray, b: FloatArray, dt: float
) -> tuple[FloatArray, FloatArray]:
    """Zero-order hold for a diagonal SSM.

    :math:`\\bar a = e^{\\Delta a}` and :math:`\\bar b = (e^{\\Delta a} - 1)/a \\cdot b`.

    Gu, Gupta, Goel and Ré (2022), S4D.

    Parameters
    ----------
    a
        ``(N,)`` diagonal of the continuous-time state matrix, each entry negative.
    b
        ``(N,)`` continuous-time input vector.
    dt
        Step size :math:`\\Delta`, positive, in the time unit of ``a``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(N, N)`` diagonal :math:`\\bar A` and ``(N,)`` :math:`\\bar B`.
    """
    av = float_array(a, "a", 1)
    bv = float_array(b, "b", 1)
    _validation.positive(dt, "dt")
    if np.any(av >= 0):
        raise ValueError("a must be negative")
    return np.diag(np.exp(dt * av)), np.expm1(dt * av) / av * bv


def ssm_recurrent(Ab: FloatArray, Bb: FloatArray, C: FloatArray, u: FloatArray) -> ScanResult:
    """Run :math:`h_k = \\bar A h_{k-1} + \\bar B u_k`, :math:`y_k = C h_k` from :math:`h_{-1} = 0`.

    Parameters
    ----------
    Ab
        ``(N, N)`` discrete state matrix :math:`\\bar A`.
    Bb
        ``(N,)`` discrete input vector :math:`\\bar B`.
    C
        ``(N,)`` output vector.
    u
        ``(T,)`` input signal.

    Returns
    -------
    ScanResult
        Outputs ``(T,)`` and the final ``(N,)`` state.
    """
    Am = float_array(Ab, "Ab", 2)
    Bv = float_array(Bb, "Bb", 1)
    Cv = float_array(C, "C", 1)
    U = float_array(u, "u", 1)
    h = np.zeros(Am.shape[0])
    y = np.empty(U.size)
    for i in range(U.size):
        h = Am @ h + Bv * U[i]
        y[i] = Cv @ h
    return ScanResult(outputs=y, state=h)


def ssm_kernel(Ab: FloatArray, Bb: FloatArray, C: FloatArray, L: int) -> FloatArray:
    """The SSM convolution kernel :math:`\\bar K_j = C \\bar A^j \\bar B` for :math:`j < L`.

    Gu, Goel and Ré (2022), eq. 5, computed by repeated multiplication.

    Parameters
    ----------
    Ab
        ``(N, N)`` discrete state matrix :math:`\\bar A`.
    Bb
        ``(N,)`` discrete input vector :math:`\\bar B`.
    C
        ``(N,)`` output vector.
    L
        Number of kernel entries.

    Returns
    -------
    numpy.ndarray
        ``(L,)`` kernel, the response to a unit impulse.

    Examples
    --------
    >>> ssm_kernel(np.array([[0.5]]), np.array([1.0]), np.array([2.0]), 3).tolist()
    [2.0, 1.0, 0.5]
    """
    Am = float_array(Ab, "Ab", 2)
    x = float_array(Bb, "Bb", 1)
    Cv = float_array(C, "C", 1)
    _validation.integer(L, "L", 1)
    K = np.empty(L)
    for j in range(L):
        K[j] = Cv @ x
        x = Am @ x
    return K


def ssm_convolution(kernel: FloatArray, u: FloatArray) -> FloatArray:
    """Causal convolution :math:`y_k = \\sum_{j \\le k} \\bar K_j u_{k-j}` by FFT.

    Parameters
    ----------
    kernel
        ``(L,)`` kernel from :func:`ssm_kernel`; a short one cuts off older inputs.
    u
        ``(T,)`` input signal.

    Returns
    -------
    numpy.ndarray
        ``(T,)`` outputs, equal to :func:`ssm_recurrent` when the kernel has length ``T``.
    """
    K = float_array(kernel, "kernel", 1)
    U = float_array(u, "u", 1)
    n = K.size + U.size
    return np.fft.irfft(np.fft.rfft(K, n) * np.fft.rfft(U, n), n)[: U.size]
