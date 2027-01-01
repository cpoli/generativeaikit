"""Trust-region policy optimization and generalized advantage estimation.

Two results of 2015 that PPO took over. Generalized advantage estimation (GAE) turns a
value function that is only roughly right into advantages, with one parameter that trades
bias for variance. Trust-region policy optimization (TRPO) bounds how far one update may
move the policy, measured in KL divergence, not in parameters. Both are written here for
plain arrays and a tabular softmax policy, where the Fisher matrix is known exactly.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

__all__ = ["conjugate_gradient", "gae", "policy_kl", "softmax_fisher", "trust_region_step"]


def gae(
    rewards: npt.ArrayLike, values: npt.ArrayLike, gamma: float = 1.0, lam: float = 0.95
) -> FloatArray:
    r"""Generalized advantage estimates.

    With the residuals :math:`\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)`,

    .. math:: \hat A_t = \sum_{l \ge 0} (\gamma \lambda)^l\, \delta_{t+l} .

    ``lam=0`` keeps one residual (low variance, biased by the errors of :math:`V`);
    ``lam=1`` is the return minus the baseline (unbiased, high variance).

    Parameters
    ----------
    rewards : array_like
        Shape (B, T). One episode per row.
    values : array_like
        Shape (B, T + 1). :math:`V(s_t)`, with the value of the final state last (0 if it is
        terminal).
    gamma, lam
        Discount and mixing parameter, both in [0, 1].

    Returns
    -------
    numpy.ndarray
        Shape (B, T). The advantages.

    Raises
    ------
    ValueError
        The shapes do not match, or ``gamma`` or ``lam`` lies outside [0, 1].

    References
    ----------
    Schulman, Moritz, Levine, Jordan and Abbeel, "High-dimensional continuous control using
    generalized advantage estimation" (2015), arXiv:1506.02438.

    Examples
    --------
    >>> from generativeaikit.alignment import gae
    >>> gae([[0.0, 0.0, 1.0]], [[0.5, 0.5, 0.5, 0.0]], lam=1.0).round(3)
    array([[0.5, 0.5, 0.5]])
    >>> gae([[0.0, 0.0, 1.0]], [[0.5, 0.5, 0.5, 0.0]], lam=0.0).round(3)
    array([[0. , 0. , 0.5]])
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if r.ndim != 2 or v.shape != (r.shape[0], r.shape[1] + 1):
        raise ValueError(f"need (B, T) rewards and (B, T + 1) values, not {r.shape}, {v.shape}")
    for x, name in [(gamma, "gamma"), (lam, "lam")]:
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1], not {x!r}")
    delta = r + gamma * v[:, 1:] - v[:, :-1]
    out = np.zeros_like(r)
    run = np.zeros(len(r))
    for t in range(r.shape[1] - 1, -1, -1):
        run = delta[:, t] + gamma * lam * run
        out[:, t] = run
    return out


def conjugate_gradient(
    product: Callable[[FloatArray], FloatArray],
    b: npt.ArrayLike,
    iterations: int = 10,
    tol: float = 1e-10,
) -> FloatArray:
    """Solve ``A x = b`` from products ``A v`` alone, for a symmetric positive ``A``.

    TRPO's way to the natural gradient: the Fisher matrix of a network is too large to
    store, but its product with a vector costs about one gradient.

    Parameters
    ----------
    product
        Maps an array shaped like ``b`` to ``A`` times it.
    b : array_like
        Right-hand side, of any shape.
    iterations
        The most steps to take; as many as distinct eigenvalues give the exact solution.
    tol
        Stop when the squared residual falls below this.

    Returns
    -------
    numpy.ndarray
        The solution, shaped like ``b``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.alignment import conjugate_gradient
    >>> A = np.array([[4.0, 1.0], [1.0, 3.0]])
    >>> conjugate_gradient(lambda v: A @ v, [1.0, 2.0]).round(4)
    array([0.0909, 0.6364])
    """
    r = np.array(b, dtype=np.float64)
    x, p, rr = np.zeros_like(r), r.copy(), float((r * r).sum())
    for _ in range(iterations):
        if rr < tol:
            break
        ap = product(p)
        step = rr / float((p * ap).sum())
        x = x + step * p
        r = r - step * ap
        new = float((r * r).sum())
        p, rr = r + new / rr * p, new
    return x


def _softmax(z: FloatArray) -> FloatArray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    out: FloatArray = e / e.sum(axis=-1, keepdims=True)
    return out


def policy_kl(old: npt.ArrayLike, new: npt.ArrayLike, weights: npt.ArrayLike) -> float:
    r"""Mean :math:`\mathrm{KL}(\pi_{\text{old}} \,\|\, \pi_{\text{new}})` over the states.

    Parameters
    ----------
    old, new : array_like
        Shape (S, A). Logits of the two softmax policies.
    weights : array_like
        Shape (S,). How often each state is visited under the old policy, summing to 1.

    Returns
    -------
    float
        The divergence, in nats.

    Examples
    --------
    >>> from generativeaikit.alignment import policy_kl
    >>> round(policy_kl([[0.0, 0.0]], [[1.0, 0.0]], [1.0]), 4)
    0.1201
    """
    p, q = _softmax(np.asarray(old, dtype=np.float64)), _softmax(np.asarray(new, dtype=np.float64))
    return float(np.asarray(weights) @ (p * (np.log(p) - np.log(q))).sum(axis=-1))


def softmax_fisher(
    logits: npt.ArrayLike, weights: npt.ArrayLike, damping: float = 1e-6
) -> Callable[[FloatArray], FloatArray]:
    r"""Products with the Fisher matrix of a tabular softmax policy.

    For one state the matrix is :math:`\operatorname{diag}(\pi) - \pi\pi^\top`, the Hessian
    of the KL divergence at zero step; the states are weighted by how often they occur.

    Parameters
    ----------
    logits : array_like
        Shape (S, A). The policy.
    weights : array_like
        Shape (S,). State frequencies.
    damping
        Multiple of the identity that is added, because shifting all logits of a state
        changes nothing and makes the matrix singular.

    Returns
    -------
    callable
        Maps an (S, A) array to the product, for :func:`conjugate_gradient`.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.alignment import softmax_fisher
    >>> softmax_fisher([[0.0, 0.0]], [1.0], damping=0.0)(np.array([[1.0, 0.0]]))
    array([[ 0.25, -0.25]])
    """
    pi = _softmax(np.asarray(logits, dtype=np.float64))
    w = np.asarray(weights, dtype=np.float64)[:, None]

    def product(v: FloatArray) -> FloatArray:
        out: FloatArray = w * pi * (v - (pi * v).sum(axis=-1, keepdims=True)) + damping * v
        return out

    return product


def trust_region_step(
    logits: npt.ArrayLike,
    gradient: npt.ArrayLike,
    weights: npt.ArrayLike,
    surrogate: Callable[[FloatArray], float],
    delta: float = 0.01,
    backtracks: int = 10,
) -> FloatArray:
    r"""One TRPO update: a natural-gradient step onto the edge of the trust region.

    Solves :math:`F x = g` by :func:`conjugate_gradient`, scales the step to
    :math:`\sqrt{2\delta / x^\top F x}`, where the quadratic model of the KL equals
    :math:`\delta`, and halves it until the true KL is within :math:`\delta` and the
    surrogate has improved.

    Parameters
    ----------
    logits : array_like
        Shape (S, A). The current policy.
    gradient : array_like
        Shape (S, A). Gradient of ``surrogate`` at ``logits``.
    weights : array_like
        Shape (S,). State frequencies under the current policy.
    surrogate
        Maps logits to the estimated objective, to be increased.
    delta
        Largest mean KL from the current policy, in nats.
    backtracks
        Halvings to try.

    Returns
    -------
    numpy.ndarray
        Shape (S, A). The new logits; a copy of the old ones if no step was accepted.

    Raises
    ------
    ValueError
        ``delta`` is not positive.

    References
    ----------
    Schulman, Levine, Moritz, Jordan and Abbeel, "Trust region policy optimization",
    ICML (2015), arXiv:1502.05477.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.alignment import policy_kl, trust_region_step
    >>> start, gain = np.zeros((1, 2)), np.array([1.0, 0.0])
    >>> def value(z):
    ...     return float(np.exp(z[0]) @ gain / np.exp(z[0]).sum())
    >>> new = trust_region_step(start, [[0.25, -0.25]], [1.0], value, delta=0.01)
    >>> policy_kl(start, new, [1.0]) <= 0.01, value(new) > value(start)
    (True, True)
    """
    if delta <= 0:
        raise ValueError(f"delta must be positive, not {delta!r}")
    z = np.array(logits, dtype=np.float64)
    fisher = softmax_fisher(z, weights)
    x = conjugate_gradient(fisher, gradient, iterations=z.size)
    size = float((x * fisher(x)).sum())
    if size <= 0:
        return z
    step = np.sqrt(2 * delta / size) * x
    before = surrogate(z)
    for _ in range(backtracks):
        new: FloatArray = z + step
        if policy_kl(z, new, weights) <= delta and surrogate(new) > before:
            return new
        step = step / 2
    return z
