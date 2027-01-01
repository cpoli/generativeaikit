"""Policy-gradient losses: REINFORCE, PPO with a KL penalty, GRPO and self-distilled RLVR.

Every loss takes the current policy's token log-probabilities as a
:class:`~generativeaikit.neural.Tensor` ``(B, T)`` (from
:func:`~generativeaikit.alignment.token_logprobs`) and plain arrays for everything held fixed during
the update (the sampling policy's log-probabilities, the reference policy's, the advantages and the
response mask). The losses are minimized.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

FloatArray = npt.NDArray[np.float64]

__all__ = [
    "clip_fraction",
    "grpo_advantages",
    "grpo_loss",
    "kl_penalized_rewards",
    "ppo_loss",
    "reinforce_loss",
    "returns_to_go",
    "self_distilled_advantages",
    "whiten",
]


def _mask(mask: npt.ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    m = np.asarray(mask, dtype=np.float64)
    if m.shape != shape:
        raise ValueError(f"mask has shape {m.shape}, the log-probabilities {shape}")
    if not (m.sum(axis=1) > 0).all():
        raise ValueError("every row needs at least one response token")
    return m


def whiten(x: npt.ArrayLike, mask: npt.ArrayLike | None = None, eps: float = 1e-8) -> FloatArray:
    """``(x - mean) / (std + eps)`` over the masked entries (all entries by default).

    Parameters
    ----------
    x
        Values of any shape.
    mask
        Entries to use, same shape as ``x``; all of them if ``None``.
    eps
        Added to the standard deviation, so that constant input gives zeros.

    Returns
    -------
    numpy.ndarray
        Same shape as ``x``, zero outside the mask.

    Examples
    --------
    >>> whiten([1.0, 3.0]).round(6).tolist()
    [-1.0, 1.0]
    """
    v = np.asarray(x, dtype=np.float64)
    m = np.ones_like(v, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    mu, sd = v[m].mean(), v[m].std()
    out: FloatArray = np.where(m, (v - mu) / (sd + eps), 0.0)
    return out


def reinforce_loss(logp: nn.Tensor, mask: npt.ArrayLike, advantages: npt.ArrayLike) -> nn.Tensor:
    r"""REINFORCE: ``-mean_i A_i sum_t log pi(y_it)`` (Williams 1992).

    Its gradient is the score-function estimate of :math:`-\nabla_\theta \mathbb E[R]`
    when ``A_i`` is the reward minus a baseline that does not depend on ``y_i``.

    Parameters
    ----------
    logp
        ``(B, T)`` token log-probabilities of the current policy.
    mask
        ``(B, T)`` response tokens.
    advantages
        ``(B,)`` sequence-level advantages.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss, to minimize.

    Raises
    ------
    ValueError
        Mismatched shapes, or a row without response tokens.

    References
    ----------
    R. J. Williams, "Simple statistical gradient-following algorithms for connectionist
    reinforcement learning", *Machine Learning* 8, 229-256, 1992.
    """
    m = _mask(mask, logp.shape)
    a = np.asarray(advantages, dtype=np.float64).reshape(-1, 1)
    return -(logp * (m * a)).sum() / logp.shape[0]


def kl_penalized_rewards(
    reward: npt.ArrayLike,
    logp_old: npt.ArrayLike,
    logp_ref: npt.ArrayLike,
    mask: npt.ArrayLike,
    beta: float,
) -> FloatArray:
    r"""Per-token rewards ``-beta (log pi - log pi_ref)`` plus the score on the last token.

    Summed over a response this is :math:`r(x, y) - \beta \log \pi(y|x)/\pi_{ref}(y|x)`,
    the KL-regularized objective of Ziegler et al. (2019) and InstructGPT.

    Parameters
    ----------
    reward
        ``(B,)`` sequence rewards.
    logp_old
        ``(B, T)`` log-probabilities under the sampling policy.
    logp_ref
        ``(B, T)`` log-probabilities under the reference policy.
    mask
        ``(B, T)``, true on response tokens.
    beta
        The KL coefficient; 0 leaves only the sequence reward.

    Returns
    -------
    numpy.ndarray
        ``(B, T)`` token rewards, zero outside the mask.

    Examples
    --------
    >>> kl_penalized_rewards([1.0], [[0.0, -1.0]], [[0.0, -2.0]], [[0, 1]], 0.5).tolist()
    [[0.0, 0.5]]
    """
    m = np.asarray(mask, dtype=bool)
    r = beta * (np.asarray(logp_ref, dtype=np.float64) - np.asarray(logp_old)) * m
    last = m.shape[1] - 1 - np.argmax(m[:, ::-1], axis=1)
    r[np.arange(m.shape[0]), last] += np.asarray(reward, dtype=np.float64)
    out: FloatArray = r
    return out


def returns_to_go(rewards: npt.ArrayLike, mask: npt.ArrayLike, gamma: float = 1.0) -> FloatArray:
    """``G_t = sum_{s >= t} gamma^(s - t) r_s`` over the masked tokens, zero elsewhere.

    Parameters
    ----------
    rewards
        ``(B, T)`` token rewards.
    mask
        ``(B, T)``, true on response tokens.
    gamma
        Discount per token.

    Returns
    -------
    numpy.ndarray
        ``(B, T)`` returns.

    Examples
    --------
    >>> returns_to_go([[1.0, 2.0, 3.0]], [[1, 1, 1]], gamma=0.5).tolist()
    [[2.75, 3.5, 3.0]]
    """
    r = np.asarray(rewards, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    out = np.zeros_like(r)
    run = np.zeros(r.shape[0])
    for t in range(r.shape[1] - 1, -1, -1):
        run = np.where(m[:, t], r[:, t] + gamma * run, run)
        out[:, t] = np.where(m[:, t], run, 0.0)
    return out


def _surrogate(
    logp: nn.Tensor, logp_old: npt.ArrayLike, advantages: FloatArray, clip: float
) -> tuple[nn.Tensor, FloatArray]:
    """``min(rho A, clip(rho) A)`` elementwise, and where the clip is active."""
    if clip <= 0:
        raise ValueError(f"clip must be positive, not {clip!r}")
    rho = nn.exp(logp - np.asarray(logp_old, dtype=np.float64))
    r = rho.data
    active = ((advantages > 0) & (r > 1 + clip)) | ((advantages < 0) & (r < 1 - clip))
    flat = np.clip(r, 1 - clip, 1 + clip) * advantages
    return nn.where(active, flat, rho * advantages), active.astype(np.float64)


def ppo_loss(
    logp: nn.Tensor,
    logp_old: npt.ArrayLike,
    advantages: npt.ArrayLike,
    mask: npt.ArrayLike,
    clip: float = 0.2,
) -> nn.Tensor:
    r"""PPO's clipped surrogate, averaged over response tokens (Schulman et al. 2017).

    .. math::

        L = -\frac{1}{\sum m}\sum_{i,t} m_{it}\min\big(\rho_{it}A_{it},\;
        \mathrm{clip}(\rho_{it}, 1-\epsilon, 1+\epsilon)A_{it}\big),
        \qquad \rho = \pi_\theta / \pi_{old}.

    Parameters
    ----------
    logp
        ``(B, T)`` current token log-probabilities.
    logp_old
        ``(B, T)`` the sampling policy's.
    advantages
        ``(B, T)`` token advantages, or ``(B,)`` for one per sequence.
    mask
        ``(B, T)`` response tokens.
    clip
        ``epsilon``.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss, to minimize.

    Raises
    ------
    ValueError
        Mismatched shapes, a row without response tokens, or ``clip`` not positive.

    References
    ----------
    J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, "Proximal policy
    optimization algorithms", arXiv:1707.06347, 2017.
    """
    m = _mask(mask, logp.shape)
    a = np.broadcast_to(np.asarray(advantages, dtype=np.float64).reshape(len(m), -1), m.shape)
    s, _ = _surrogate(logp, logp_old, a, clip)
    out: nn.Tensor = -(s * m).sum() / float(m.sum())
    return out


def clip_fraction(
    logp: npt.ArrayLike,
    logp_old: npt.ArrayLike,
    advantages: npt.ArrayLike,
    mask: npt.ArrayLike,
    clip: float = 0.2,
) -> float:
    """Fraction of response tokens whose PPO ratio is clipped, so that no gradient flows.

    Parameters
    ----------
    logp
        ``(B, T)`` current token log-probabilities.
    logp_old
        ``(B, T)`` log-probabilities under the sampling policy.
    advantages
        ``(B, T)`` token advantages, or ``(B,)`` for one per sequence.
    mask
        ``(B, T)``, true on response tokens.
    clip
        ``epsilon``, the half-width of the unclipped range of the ratio.

    Returns
    -------
    float
        A fraction in ``[0, 1]``.

    Raises
    ------
    ValueError
        ``clip`` is not positive.
    """
    m = np.asarray(mask, dtype=np.float64)
    a = np.broadcast_to(np.asarray(advantages, dtype=np.float64).reshape(len(m), -1), m.shape)
    _, active = _surrogate(nn.Tensor(np.asarray(logp, dtype=np.float64)), logp_old, a, clip)
    return float((active * m).sum() / m.sum())


def grpo_advantages(rewards: npt.ArrayLike, group: int, eps: float = 1e-8) -> FloatArray:
    """``(R_i - mean_G) / (std_G + eps)`` within consecutive groups of ``group`` responses.

    Parameters
    ----------
    rewards
        ``(B,)`` rewards, the responses to one prompt next to each other.
    group
        Responses per prompt, ``G``.
    eps
        Added to the standard deviation, so that a group with equal rewards gets zeros.

    Returns
    -------
    numpy.ndarray
        ``(B,)`` advantages with mean zero in each group.

    Raises
    ------
    ValueError
        The number of rewards is not a multiple of ``group``.

    Examples
    --------
    >>> grpo_advantages([1.0, 0.0, 2.0, 2.0], group=2).round(6).tolist()
    [1.0, -1.0, 0.0, 0.0]

    References
    ----------
    Z. Shao et al., "DeepSeekMath: pushing the limits of mathematical reasoning in open
    language models", arXiv:2402.03300, 2024, eq. 4.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if group < 1 or r.size % group:
        raise ValueError(f"{r.size} rewards do not split into groups of {group}")
    g = r.reshape(-1, group)
    out: FloatArray = (g - g.mean(axis=1, keepdims=True)) / (g.std(axis=1, keepdims=True) + eps)
    return out.reshape(-1)


def grpo_loss(
    logp: nn.Tensor,
    logp_old: npt.ArrayLike,
    logp_ref: npt.ArrayLike | None,
    advantages: npt.ArrayLike,
    mask: npt.ArrayLike,
    clip: float = 0.2,
    beta: float = 0.04,
) -> nn.Tensor:
    r"""GRPO: a clipped surrogate normalized per response, with a k3 KL to the reference.

    .. math::

        L = -\frac1G\sum_i\frac{1}{|y_i|}\sum_t\Big[\min\big(\rho_{it}\hat A_{it},
        \mathrm{clip}(\rho_{it})\hat A_{it}\big) - \beta\big(e^{q_{it}} - q_{it} - 1\big)\Big],
        \qquad q = \log\pi_{ref} - \log\pi_\theta.

    Parameters
    ----------
    logp, logp_old, mask
        As in :func:`ppo_loss`.
    logp_ref
        ``(B, T)`` the reference policy's log-probabilities, or ``None`` (or ``beta = 0``)
        for no KL term, as in R1-Zero-style training without a reference.
    advantages
        ``(B,)`` from :func:`grpo_advantages`, or ``(B, T)`` token advantages (as from
        :func:`self_distilled_advantages`).
    clip, beta
        ``epsilon`` and the KL coefficient.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss, to minimize.

    Raises
    ------
    ValueError
        Mismatched shapes, a row without response tokens, or ``clip`` not positive.

    References
    ----------
    Shao et al. (2024), eq. 3; the unbiased k3 estimator is J. Schulman, "Approximating KL
    divergence", 2020.
    """
    m = _mask(mask, logp.shape)
    a = np.broadcast_to(np.asarray(advantages, dtype=np.float64).reshape(len(m), -1), m.shape)
    s, _ = _surrogate(logp, logp_old, a, clip)
    if logp_ref is not None and beta:
        q = np.asarray(logp_ref, dtype=np.float64) - logp
        s = s - beta * (nn.exp(q) - q - 1.0)
    per = (s * m).sum(axis=1) / m.sum(axis=1)
    return -per.mean()


def self_distilled_advantages(
    advantages: npt.ArrayLike,
    logp_student: npt.ArrayLike,
    logp_teacher: npt.ArrayLike,
    mask: npt.ArrayLike,
    lam: float,
    eps_w: float = 0.2,
) -> FloatArray:
    r"""Token advantages of self-distilled RLVR (RLSD; Yang et al. 2026).

    The teacher is the same policy shown privileged information (the reference answer).
    Where it is more confident in a token than the student, a correct response's token
    gets more credit and a wrong one's more blame:

    .. math::

        \Delta_t = \log\pi(y_t|x, r, y_{<t}) - \log\pi(y_t|x, y_{<t}),\quad
        w_t = e^{\mathrm{sign}(A)\Delta_t},\quad
        \hat A_t = A\big((1-\lambda) + \lambda\,\mathrm{clip}(w_t, 1-\epsilon_w,
        1+\epsilon_w)\big).

    ``lam = 0`` recovers GRPO's constant advantage.

    Parameters
    ----------
    advantages
        ``(B,)`` sequence advantages ``A``, from :func:`grpo_advantages`.
    logp_student
        ``(B, T)`` log-probabilities without the privileged information.
    logp_teacher
        ``(B, T)`` log-probabilities of the same tokens with it.
    mask
        ``(B, T)``, true on response tokens.
    lam
        Mixing weight of the teacher, in ``[0, 1]``.
    eps_w
        Half-width of the range the token weights are clipped to.

    Returns
    -------
    numpy.ndarray
        ``(B, T)`` token advantages, zero outside the mask.

    Raises
    ------
    ValueError
        ``lam`` outside ``[0, 1]``.

    Examples
    --------
    >>> self_distilled_advantages([1.0], [[-1.0]], [[0.0]], [[1]], lam=1.0).tolist()
    [[1.2]]

    References
    ----------
    C. Yang et al., "Self-distilled RLVR", arXiv:2604.03128, 2026.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must lie in [0, 1], not {lam!r}")
    m = np.asarray(mask, dtype=bool)
    a = np.asarray(advantages, dtype=np.float64).reshape(-1, 1)
    delta = np.asarray(logp_teacher, dtype=np.float64) - np.asarray(logp_student)
    w = np.exp(np.sign(a) * delta)
    out: FloatArray = np.where(m, a * ((1 - lam) + lam * np.clip(w, 1 - eps_w, 1 + eps_w)), 0.0)
    return out
