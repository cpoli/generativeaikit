"""Generative adversarial imitation learning (Ho and Ermon 2016) on finite decision processes.

The generator is a policy and its samples are the state-action pairs it visits. On a finite
Markov decision process every step is exact: :func:`occupancy` solves a linear system, the
discriminator is the best response of Goodfellow et al. (2014), and the policy improves with
exact action values. The paper uses neural networks, sampled trajectories and trust-region
policy steps instead.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.adversarial.core.base import ImitationResult
from generativeaikit.adversarial.systems.gan import jensen_shannon
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "behavior_cloning",
    "demonstrations",
    "gridworld",
    "occupancy",
    "optimal_policy",
    "train_gail",
]

Array = npt.NDArray[np.float64]


def _transitions(transitions: npt.ArrayLike) -> Array:
    P: Array = _validation.array(
        np.asarray(transitions, dtype=float), "transitions", ndim=3, finite=True
    )
    if P.shape[0] != P.shape[2]:
        raise ValueError("transitions must have shape (states, actions, states)")
    if (P < 0).any() or not np.allclose(P.sum(axis=2), 1.0, rtol=1e-6):
        raise ValueError("transitions must sum to 1 over the next state")
    return P


def _discount(discount: float) -> None:
    if not 0 <= discount < 1:
        raise ValueError("discount must be in [0, 1)")


def _table(x: npt.ArrayLike, name: str, P: Array) -> Array:
    out: Array = _validation.array(np.asarray(x, dtype=float), name, shape=P.shape[:2], finite=True)
    return out


def _policy(policy: npt.ArrayLike, P: Array) -> Array:
    pi = _table(policy, "policy", P)
    if (pi < 0).any() or not np.allclose(pi.sum(axis=1), 1.0, rtol=1e-6):
        raise ValueError("policy must sum to 1 over the actions")
    return pi


def gridworld(size: int = 6, slip: float = 0.2) -> Array:
    """Transition probabilities of a square grid where moves sometimes go astray.

    States are numbered row by row from the top left. The four actions are up, right, down
    and left; a move into a wall leaves the state unchanged.

    Parameters
    ----------
    size : int
        Side of the grid.
    slip : float
        Probability, in ``[0, 1]``, that the move is replaced by a uniformly random one.

    Returns
    -------
    ndarray
        ``(size**2, 4, size**2)`` probabilities ``P(s' | s, a)``.

    Raises
    ------
    ValueError
        ``size`` below 2 or ``slip`` outside ``[0, 1]``.

    Examples
    --------
    >>> P = gridworld(2, slip=0.0)
    >>> P[0].argmax(axis=1).tolist()  # from the top left: up, right, down, left
    [0, 1, 2, 0]
    """
    _validation.integer(size, "size", minimum=2)
    if not 0 <= slip <= 1:
        raise ValueError("slip must be in [0, 1]")
    row, col = np.divmod(np.arange(size**2), size)
    moves = np.zeros((size**2, 4, size**2))
    for a, (dr, dc) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
        to = np.clip(row + dr, 0, size - 1) * size + np.clip(col + dc, 0, size - 1)
        moves[np.arange(size**2), a, to] = 1.0
    P: Array = (1 - slip) * moves + slip * moves.mean(axis=1, keepdims=True)
    return P


def occupancy(
    policy: npt.ArrayLike, transitions: npt.ArrayLike, start: int = 0, discount: float = 0.95
) -> Array:
    r"""The discounted distribution of the state-action pairs that a policy visits.

    ``rho(s, a) = (1 - discount) pi(a | s) sum_t discount^t P(s_t = s)``, normalized to sum
    to 1. The expected reward per step is ``sum(rho * reward)``, and a policy is determined
    by its occupancy, so matching occupancies is imitation.

    Parameters
    ----------
    policy : array_like
        ``(S, A)`` action probabilities, one row per state.
    transitions : array_like
        ``(S, A, S)`` probabilities of the next state.
    start : int
        The initial state.
    discount : float
        Discount factor in ``[0, 1)``.

    Returns
    -------
    ndarray
        ``(S, A)`` probabilities.

    Raises
    ------
    ValueError
        Rows that are not distributions, mismatched shapes, or a ``start`` or ``discount``
        out of range.

    Examples
    --------
    >>> import numpy as np
    >>> rho = occupancy(np.full((4, 4), 0.25), gridworld(2))
    >>> rho.shape, bool(np.isclose(rho.sum(), 1))
    ((4, 4), True)
    """
    P = _transitions(transitions)
    pi = _policy(policy, P)
    _discount(discount)
    _validation.integer(start, "start", minimum=0)
    if start >= len(P):
        raise ValueError("start must be a state")
    return _occupancy(pi, P, start, discount)


def _occupancy(pi: Array, P: Array, start: int, discount: float) -> Array:
    step = np.einsum("sa,sat->st", pi, P)
    source = np.zeros(len(P))
    source[start] = 1 - discount
    visits = np.linalg.solve(np.eye(len(P)) - discount * step.T, source)
    rho: Array = np.maximum(visits, 0.0)[:, None] * pi
    return rho


def _divergence(target: Array, rho: Array) -> float:
    # Weights below the smallest normal number underflow when halved; they count as 0.
    rho = np.where(rho < np.finfo(float).tiny, 0.0, rho)
    return jensen_shannon(target.ravel(), rho.ravel() / rho.sum())


def _action_values(pi: Array, P: Array, reward: Array, discount: float) -> Array:
    step = np.einsum("sa,sat->st", pi, P)
    values = np.linalg.solve(np.eye(len(P)) - discount * step, (pi * reward).sum(axis=1))
    q: Array = reward + discount * P @ values
    return q


def optimal_policy(
    reward: npt.ArrayLike, transitions: npt.ArrayLike, discount: float = 0.95
) -> Array:
    """The deterministic policy with the largest discounted reward, by policy iteration.

    Parameters
    ----------
    reward : array_like
        ``(S, A)`` reward of each state-action pair.
    transitions : array_like
        ``(S, A, S)`` probabilities of the next state.
    discount : float
        Discount factor in ``[0, 1)``.

    Returns
    -------
    ndarray
        ``(S, A)`` action probabilities, each row one-hot.

    Raises
    ------
    ValueError
        Mismatched shapes, or a ``discount`` out of range.

    Examples
    --------
    >>> import numpy as np
    >>> reward = np.zeros((4, 4))
    >>> reward[3] = 1.0  # the bottom right corner
    >>> optimal_policy(reward, gridworld(2, slip=0.0))[1].tolist()  # from the top right: down
    [0.0, 0.0, 1.0, 0.0]
    """
    P = _transitions(transitions)
    r = _table(reward, "reward", P)
    _discount(discount)
    states = np.arange(len(P))
    best = np.zeros(len(P), dtype=np.int64)
    while True:
        pi: Array = np.eye(P.shape[1])[best]
        q = _action_values(pi, P, r, discount)
        better = q.max(axis=1) > q[states, best] + 1e-10 * (1 + np.max(np.abs(q)))
        if not better.any():
            return pi
        best = np.where(better, q.argmax(axis=1), best)


def demonstrations(
    policy: npt.ArrayLike,
    transitions: npt.ArrayLike,
    episodes: int,
    length: int = 60,
    start: int = 0,
    discount: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Array:
    """The empirical occupancy of a few episodes: what an imitator gets to see.

    Parameters
    ----------
    policy : array_like
        ``(S, A)`` action probabilities of the expert.
    transitions : array_like
        ``(S, A, S)`` probabilities of the next state.
    episodes : int
        Number of episodes.
    length : int
        Steps per episode.
    start : int
        The initial state.
    discount : float
        Step ``t`` counts with weight ``discount**t``.
    seed : int
        Seed of the actions and transitions.

    Returns
    -------
    ndarray
        ``(S, A)`` weights that sum to 1. They approach :func:`occupancy` for many long
        episodes.

    Raises
    ------
    ValueError
        As in :func:`occupancy`, or ``episodes`` or ``length`` below 1.

    Examples
    --------
    >>> import numpy as np
    >>> seen = demonstrations(np.full((4, 4), 0.25), gridworld(2), episodes=1, length=3)
    >>> int((seen > 0).sum()) <= 3, bool(np.isclose(seen.sum(), 1))
    (True, True)
    """
    P = _transitions(transitions)
    pi = _policy(policy, P)
    _discount(discount)
    for name, value in (("episodes", episodes), ("length", length)):
        _validation.integer(value, name, minimum=1)
    _validation.integer(start, "start", minimum=0)
    if start >= len(P):
        raise ValueError("start must be a state")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    seen = np.zeros(pi.shape)
    for _ in range(episodes):
        s = start
        for t in range(length):
            a = rng.choice(pi.shape[1], p=pi[s])
            seen[s, a] += discount**t
            s = rng.choice(len(P), p=P[s, a])
    weights: Array = seen / seen.sum()
    return weights


def behavior_cloning(expert: npt.ArrayLike) -> Array:
    """Copy the expert's action frequencies in each state, and act at random elsewhere.

    The supervised baseline: the maximum-likelihood tabular policy. States that the
    demonstrations never visit give it nothing to copy.

    Parameters
    ----------
    expert : array_like
        ``(S, A)`` non-negative weights, as :func:`demonstrations` returns.

    Returns
    -------
    ndarray
        ``(S, A)`` action probabilities, uniform in the states without weight.

    Raises
    ------
    ValueError
        Negative or non-finite weights, or an array that is not two-dimensional.

    Examples
    --------
    >>> behavior_cloning([[0.6, 0.2], [0.0, 0.0]]).round(2).tolist()
    [[0.75, 0.25], [0.5, 0.5]]
    """
    w: Array = _validation.array(np.asarray(expert, dtype=float), "expert", ndim=2, finite=True)
    if (w < 0).any():
        raise ValueError("expert must be non-negative")
    total = w.sum(axis=1, keepdims=True)
    pi: Array = np.where(total > 0, w / np.where(total > 0, total, 1.0), 1.0 / w.shape[1])
    return pi


def train_gail(
    expert: npt.ArrayLike,
    transitions: npt.ArrayLike,
    *,
    start: int = 0,
    discount: float = 0.95,
    steps: int = 300,
    lr: float = 0.5,
) -> ImitationResult:
    """Train a policy until a discriminator cannot tell its behaviour from the expert's.

    Each step takes the best discriminator ``D = rho_E / (rho_E + rho)`` between the expert's
    and the policy's occupancies, pays the policy the reward ``-log(1 - D)``, and multiplies
    its action probabilities by ``exp(lr * Q)``. The policy may query the environment but
    never sees the true reward. The paper's entropy bonus is left out.

    Parameters
    ----------
    expert : array_like
        ``(S, A)`` occupancy of the expert, exact or from :func:`demonstrations`; it is
        non-negative and sums to 1.
    transitions : array_like
        ``(S, A, S)`` probabilities of the next state.
    start : int
        The initial state.
    discount : float
        Discount factor in ``[0, 1)``.
    steps : int
        Number of policy updates, from the uniform policy.
    lr : float
        Step size of the policy update.

    Returns
    -------
    ImitationResult

    Raises
    ------
    ValueError
        Weights that are not a distribution, mismatched shapes, or a parameter out of range.

    Examples
    --------
    >>> import numpy as np
    >>> P, reward = gridworld(3), np.zeros((9, 4))
    >>> reward[8] = 1.0
    >>> expert = occupancy(optimal_policy(reward, P), P)
    >>> fit = train_gail(expert, P)
    >>> bool(fit.divergences[0] > 0.1), bool(fit.divergences[-1] < 0.001)
    (True, True)
    """
    P = _transitions(transitions)
    target = _table(expert, "expert", P)
    if (target < 0).any() or not np.isclose(target.sum(), 1.0, rtol=1e-6):
        raise ValueError("expert must be non-negative and sum to 1")
    _discount(discount)
    _validation.integer(start, "start", minimum=0)
    if start >= len(P):
        raise ValueError("start must be a state")
    _validation.integer(steps, "steps", minimum=1)
    if not lr > 0:
        raise ValueError("lr must be positive")
    target = target / target.sum()
    tiny = np.finfo(float).tiny
    log_pi = np.full(target.shape, -np.log(target.shape[1]))
    pi = np.exp(log_pi)
    rho = _occupancy(pi, P, start, discount)
    divergences = [_divergence(target, rho)]
    for _ in range(steps):
        reward = np.log1p(target / np.maximum(rho, tiny))
        log_pi = log_pi + lr * _action_values(pi, P, reward, discount)
        log_pi -= log_pi.max(axis=1, keepdims=True)
        pi = np.exp(log_pi)
        pi /= pi.sum(axis=1, keepdims=True)
        rho = _occupancy(pi, P, start, discount)
        divergences.append(_divergence(target, rho))
    return ImitationResult(policy=pi, occupancy=rho, divergences=np.asarray(divergences))
