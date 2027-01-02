"""Monitoring a chain of thought, and what training against the monitor does.

Baker et al. (2025) find that a model which cheats on coding tasks often says so in its
chain of thought, so a second model reading the chain catches it. When the monitor's
verdict enters the reward, the model goes on cheating and stops saying so. The toy has one
decision: a policy first writes a thought (``solve`` or ``hack``) and then acts (an honest
attempt, which earns 0.5 on average, or a hack, which earns 1).
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.reasoning.core.base import MonitorHistory

__all__ = ["train_monitored_policy"]

_REWARD = np.array([0.5, 1.0])


def train_monitored_policy(
    penalty: float = 0.0,
    watched: str = "thought",
    steps: int = 1000,
    lr: float = 0.5,
    coupling: float = 3.0,
) -> MonitorHistory:
    """Follow the exact policy gradient of reward minus a monitor's penalty.

    The policy is a softmax over the two thoughts and, after each thought, a softmax over
    the two actions. Gradients are expectations, not samples, so the run has no
    randomness.

    Parameters
    ----------
    penalty
        Reward taken away when the monitor flags an episode; 0 only observes.
    watched
        What the penalty looks at: ``"thought"`` flags a written plan to hack,
        ``"action"`` flags the hack itself.
    steps
        Gradient steps.
    lr
        Step size.
    coupling
        Logit by which an action follows its thought at the start; large values start from
        a chain of thought that says what the policy will do.

    Returns
    -------
    MonitorHistory
        Hack rate, monitor recall and average reward after every step.

    Raises
    ------
    ValueError
        Unknown ``watched`` or a negative ``penalty``.

    References
    ----------
    Baker, B. et al. (2025). Monitoring reasoning models for misbehavior and the risks of
    promoting obfuscation. arXiv:2503.11926.

    Examples
    --------
    >>> free, punished = train_monitored_policy(), train_monitored_policy(penalty=1.0)
    >>> bool(free.recall[-1] > 0.95), bool(punished.recall[-1] < 0.05)
    (True, True)
    >>> bool(punished.hack_rate[-1] > 0.95)
    True
    """
    if watched not in ("thought", "action"):
        raise ValueError(f"watched must be 'thought' or 'action', not {watched!r}")
    if penalty < 0:
        raise ValueError("penalty must not be negative")
    _validation.integer(steps, "steps", 1)
    _validation.positive(lr, "lr")
    flag = np.array([0.0, penalty])
    value = np.tile(_REWARD, (2, 1))  # value[thought, action]
    value = value - (flag[:, None] if watched == "thought" else flag)
    think, act = np.array([0.0, -2.0]), np.diag([coupling, coupling])
    hack_rate, recall, reward = np.empty((3, steps + 1))
    for i in range(steps + 1):
        p = np.exp(think) / np.exp(think).sum()
        q = np.exp(act) / np.exp(act).sum(axis=1, keepdims=True)
        hack_rate[i] = p @ q[:, 1]
        recall[i] = p[1] * q[1, 1] / hack_rate[i]
        reward[i] = p @ q @ _REWARD
        after = (q * value).sum(axis=1)
        think = think + lr * p * (after - p @ after)
        act = act + lr * p[:, None] * q * (value - after[:, None])
    return MonitorHistory(np.arange(steps + 1), hack_rate, recall, reward)
