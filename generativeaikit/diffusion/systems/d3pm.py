"""Discrete denoising diffusion (D3PM): uniform and absorbing corruption of tokens.

References
----------
Austin, J., Johnson, D. D., Ho, J., Tarlow, D. & van den Berg, R. (2021). Structured
denoising diffusion models in discrete state-spaces. NeurIPS. arXiv:2107.03006.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import DiscreteDiffusion, FloatArray, IntArray

X0Fn = Callable[[IntArray, int], FloatArray]
"""A predictor ``p(x_0 | x_t)`` of the clean tokens, as a function of ``(x_t, t)``."""

__all__ = [
    "X0Fn",
    "absorbing_process",
    "categorical",
    "d3pm_loss",
    "d3pm_sample",
    "model_x0_probs",
    "uniform_process",
]


def _betas(T: int) -> FloatArray:
    """``beta_t = 1 / (T - t + 1)``: the token survives to step ``t`` with prob. ``1 - t/T``."""
    out: FloatArray = 1.0 / (T - np.arange(1, T + 1) + 1)
    return out


def _process(Q: FloatArray, kind: str) -> DiscreteDiffusion:
    Qbar = [np.eye(Q.shape[1])]
    for q in Q:
        Qbar.append(Qbar[-1] @ q)
    return DiscreteDiffusion(Q, np.stack(Qbar), kind)


def uniform_process(K: int, T: int) -> DiscreteDiffusion:
    """``Q_t = (1 - beta_t) I + beta_t 11^T / K`` (Austin et al. 2021, section 3.1).

    Parameters
    ----------
    K : int
        Number of token values.
    T : int
        Number of steps.

    Returns
    -------
    DiscreteDiffusion
        Process whose tokens are uniform at ``t = T``.

    Examples
    --------
    >>> p = uniform_process(4, 10)
    >>> bool(np.allclose(p.Qbar[10], 0.25))
    True
    """
    b = _betas(T)[:, None, None]
    Q: FloatArray = (1 - b) * np.eye(K) + b / K
    return _process(Q, "uniform")


def absorbing_process(K: int, T: int) -> DiscreteDiffusion:
    """``Q_t = (1 - beta_t) I + beta_t 1 e_m^T`` with a mask state ``m = K`` (section 3.1).

    Every token is masked by ``t = T``; the mask state is ``K`` and the process has ``K + 1``.

    Parameters
    ----------
    K : int
        Number of token values, without the mask.
    T : int
        Number of steps.

    Returns
    -------
    DiscreteDiffusion
        Process with ``K + 1`` states whose tokens are all masked at ``t = T``.

    Examples
    --------
    >>> p = absorbing_process(3, 5)
    >>> p.K, p.q_probs(np.array([0]), 2).round(2).tolist()
    (4, [[0.6, 0.0, 0.0, 0.4]])
    """
    b = _betas(T)[:, None, None]
    m = np.zeros(K + 1)
    m[K] = 1.0
    Q: FloatArray = (1 - b) * np.eye(K + 1) + b * m
    return _process(Q, "absorbing")


def categorical(probs: FloatArray, rng: np.random.Generator) -> IntArray:
    """One draw per row of ``probs`` (last axis), vectorized by inverse CDF.

    Parameters
    ----------
    probs : ndarray
        Probabilities, shape ``(..., K)``, summing to 1 over the last axis.
    rng : numpy.random.Generator
        Source of the draws.

    Returns
    -------
    ndarray
        Drawn indices, integers, shape ``(...)``.
    """
    u = rng.random(probs.shape[:-1] + (1,))
    idx = (np.cumsum(probs, -1) < u).sum(-1)
    out: IntArray = np.minimum(idx, probs.shape[-1] - 1).astype(np.int64)
    return out


def d3pm_loss(
    model: nn.Module,
    x0: IntArray,
    process: DiscreteDiffusion,
    rng: np.random.Generator,
    lam: float = 0.01,
) -> nn.Tensor:
    """The hybrid loss ``L_vlb + lam L_ce`` with the ``x0``-parameterization (eq. 5).

    The network maps ``(x_t, t / T)`` to logits of ``p(x0 | x_t)`` over the ``k0`` data
    states. ``p(x_{t-1} | x_t) = sum_x0 q(x_{t-1} | x_t, x0) p(x0 | x_t)`` is compared with the
    true posterior by KL; at ``t = 1`` that KL is the reconstruction term ``-log p(x0 | x_1)``.

    Parameters
    ----------
    model : Module
        Network called as ``model(x_t, t / T)``, returning logits ``(n, L, k0)``, such as a
        :class:`~generativeaikit.diffusion.TokenDenoiser`.
    x0 : ndarray
        Batch of clean tokens, integers, shape ``(n, L)``.
    process : DiscreteDiffusion
        Forward process.
    rng : numpy.random.Generator
        Source of the timesteps and the corruption.
    lam : float, default 0.01
        Weight of the cross-entropy term.

    Returns
    -------
    Tensor
        Scalar loss in nats per token.

    Examples
    --------
    >>> from generativeaikit.diffusion import TokenDenoiser
    >>> net = TokenDenoiser(4, 3, length=6, d=8, layers=1, heads=2, rng=0)
    >>> x0 = np.random.default_rng(0).integers(0, 3, (4, 6))
    >>> d3pm_loss(net, x0, absorbing_process(3, 10), np.random.default_rng(0)).shape
    ()
    """
    n, L = x0.shape
    t: IntArray = np.asarray(rng.integers(1, process.T + 1, size=n), dtype=np.int64)
    xt = categorical(process.Qbar[t[:, None], x0], rng)
    logits = model(xt, t / process.T)
    k0 = logits.shape[-1]
    M = process.posterior_matrix(xt, t[:, None], k0)
    q = np.take_along_axis(M, x0[..., None, None], 2)[..., 0, :]
    p0 = nn.reshape(nn.softmax(logits), (n * L, 1, k0))
    p = nn.reshape(nn.matmul(p0, nn.Tensor(M.reshape(n * L, k0, process.K))), (n, L, process.K))
    p = p / p.sum(axis=-1, keepdims=True)
    logq = np.log(np.where(q > 0, q, 1.0))
    kl = (q * logq).sum() / (n * L) - (nn.log(p + 1e-12) * q).sum() / (n * L)
    out: nn.Tensor = kl + lam * nn.cross_entropy(logits, x0)
    return out


def model_x0_probs(model: nn.Module, T: int) -> X0Fn:
    """Wrap a trained network as ``p(x0 | x_t)`` (softmax of its logits, no gradients).

    Parameters
    ----------
    model : Module
        Network trained with :func:`d3pm_loss`.
    T : int
        Number of steps of the process it was trained on.

    Returns
    -------
    callable
        Predictor ``p(x_t, t)``: tokens ``(n, L)`` and one timestep in, probabilities ``(n, L, k0)``
        out.
    """

    def probs(xt: IntArray, t: int) -> FloatArray:
        with nn.no_grad():
            out: FloatArray = nn.softmax(model(xt, np.full(len(xt), t / T))).data
        return out

    return probs


def d3pm_sample(
    x0_fn: X0Fn, process: DiscreteDiffusion, shape: tuple[int, int], rng: np.random.Generator
) -> IntArray:
    """Ancestral sampling from ``x_T`` (all masks, or uniform tokens) down to ``x_0``.

    Parameters
    ----------
    x0_fn : callable
        Predictor of the clean tokens ``p(x_t, t)``, from :func:`model_x0_probs` or an exact one.
    process : DiscreteDiffusion
        Forward process to reverse.
    shape : tuple of int
        Number and length of the sequences, ``(n, L)``.
    rng : numpy.random.Generator
        Source of the starting tokens and of each step.

    Returns
    -------
    ndarray
        Sampled tokens, integers, shape ``(n, L)``.

    Examples
    --------
    >>> target = np.array([[0, 1, 2, 1]])
    >>> oracle = lambda xt, t: np.eye(3)[np.broadcast_to(target, xt.shape)]
    >>> d3pm_sample(oracle, uniform_process(3, 8), (5, 4), np.random.default_rng(0))[0].tolist()
    [0, 1, 2, 1]
    """
    if process.kind == "absorbing":
        x = np.full(shape, process.K - 1, dtype=np.int64)
    else:
        x = rng.integers(0, process.K, size=shape)
    for t in range(process.T, 1, -1):
        x = categorical(process.posterior_probs(x, x0_fn(x, t), t), rng)
    p0 = x0_fn(x, 1)
    # keep only the x0 that can reach x_1: an unmasked token is its own x0
    p0 = p0 * np.moveaxis(process.Qbar[1][: p0.shape[-1], x] > 0, 0, -1)
    return categorical(p0 / p0.sum(-1, keepdims=True), rng)
