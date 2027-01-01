"""Titans: a memory trained at test time by gradient descent with momentum and forgetting.

Behrouz, Zhong and Mirrokni (2024) write each key-value pair into a memory :math:`\\mathcal M`
by one step on the associative loss
:math:`\\ell = \\tfrac12\\lVert \\mathcal M(k_t) - v_t\\rVert^2`:

.. math::

    S_t = \\eta_t S_{t-1} - \\theta_t \\nabla \\ell(\\mathcal M_{t-1}), \\qquad
    \\mathcal M_t = (1 - \\alpha_t)\\,\\mathcal M_{t-1} + S_t.

The gradient is the *surprise*; :math:`S` carries momentum ("past surprise") and
:math:`\\alpha` is a forgetting gate. A linear memory with :math:`\\eta = \\alpha = 0` is
the delta rule.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.recurrent.core.base import TitansResult
from generativeaikit.recurrent.utils.checks import FloatArray, qkv

__all__ = ["titans_linear", "titans_mlp"]


def _rates(eta: float, theta: float, alpha: float) -> None:
    _validation.probability(eta, "eta")
    _validation.positive(theta, "theta")
    _validation.probability(alpha, "alpha")


def titans_linear(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    eta: float = 0.0,
    theta: float = 1.0,
    alpha: float = 0.0,
) -> TitansResult:
    """Titans with a linear memory :math:`\\mathcal M(k) = k M`, whose gradient has a closed form.

    :math:`\\nabla_M \\ell = k_t^\\top (k_t M - v_t)`
    (Behrouz, Zhong and Mirrokni, 2024, eqs. 13-14).

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    eta
        Momentum on the surprise, in ``[0, 1]``.
    theta
        Learning rate of the inner gradient step, positive.
    alpha
        Forgetting gate, in ``[0, 1]``.

    Returns
    -------
    TitansResult
        Reads :math:`q_t M_t`, the surprise :math:`\\lVert\\nabla\\ell\\rVert_F` and the loss.
    """
    Q, K, V = qkv(q, k, v)
    _rates(eta, theta, alpha)
    M = np.zeros((K.shape[1], V.shape[1]))
    S = np.zeros_like(M)
    T = K.shape[0]
    out, surprise, losses = np.empty((T, V.shape[1])), np.empty(T), np.empty(T)
    for t in range(T):
        err = K[t] @ M - V[t]
        g = np.outer(K[t], err)
        losses[t] = 0.5 * err @ err
        surprise[t] = np.linalg.norm(g)
        S = eta * S - theta * g
        M = (1.0 - alpha) * M + S
        out[t] = Q[t] @ M
    return TitansResult(outputs=out, surprise=surprise, losses=losses)


def titans_mlp(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    hidden: int | None = 16,
    eta: float = 0.9,
    theta: float = 0.1,
    alpha: float = 0.0,
    seed: int = 0,
) -> TitansResult:
    """Titans with a deep memory :math:`\\mathcal M(k) = \\mathrm{silu}(k W_1) W_2`.

    Its gradient comes from :mod:`generativeaikit.neural`.

    The inner loop takes one engine backward pass per token; with ``hidden=None`` the memory
    is a single matrix and the result equals :func:`titans_linear`.

    Parameters
    ----------
    q, k
        ``(T, d_k)`` queries and keys.
    v
        ``(T, d_v)`` values.
    hidden
        Width of the memory MLP, or ``None`` for a linear memory.
    eta
        Momentum on the surprise, in ``[0, 1]``.
    theta
        Learning rate of the inner gradient step, positive.
    alpha
        Forgetting gate, in ``[0, 1]``.
    seed
        Seed for the initial ``W_1`` (``W_2`` starts at zero, so the first read is zero).

    Returns
    -------
    TitansResult
        Reads after each write, the surprise (gradient norm over all memory weights) and the loss.
    """
    Q, K, V = qkv(q, k, v)
    _rates(eta, theta, alpha)
    _validation.seed(seed)
    dk, dv = K.shape[1], V.shape[1]
    if hidden is None:
        params = [nn.Tensor(np.zeros((dk, dv)), requires_grad=True)]
    else:
        _validation.integer(hidden, "hidden", 1)
        rng = np.random.default_rng(seed)
        params = [
            nn.Tensor(nn.xavier_uniform((dk, hidden), rng), requires_grad=True),
            nn.Tensor(np.zeros((hidden, dv)), requires_grad=True),
        ]

    def read(x: FloatArray) -> nn.Tensor:
        h = nn.Tensor(x[None])
        if len(params) == 1:
            return h @ params[0]
        return nn.silu(h @ params[0]) @ params[1]

    momentum = [np.zeros_like(p.data) for p in params]
    T = K.shape[0]
    out, surprise, losses = np.empty((T, dv)), np.empty(T), np.empty(T)
    for t in range(T):
        for p in params:
            p.grad = None
        diff = read(K[t]) - nn.Tensor(V[t][None])
        loss = 0.5 * (diff * diff).sum()
        loss.backward()
        losses[t] = loss.item()
        grads = [p.grad for p in params]
        surprise[t] = float(np.sqrt(sum(float((g * g).sum()) for g in grads if g is not None)))
        for p, m, g in zip(params, momentum, grads, strict=True):
            m *= eta
            m -= theta * (g if g is not None else 0.0)
            p.data = (1.0 - alpha) * p.data + m
        with nn.no_grad():
            out[t] = read(Q[t]).data[0]
    return TitansResult(outputs=out, surprise=surprise, losses=losses)
