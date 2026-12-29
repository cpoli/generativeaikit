"""Direct preference optimization without a reward model: DPO, IPO and KTO.

The policy's sequence log-probabilities come in as :class:`~generativeaikit.neural.Tensor`
``(n,)`` (from :func:`~generativeaikit.alignment.sequence_logprobs`); the frozen reference
policy's as arrays. :func:`kl_optimal_policy` is the closed form all three start from.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

FloatArray = npt.NDArray[np.float64]

__all__ = [
    "dpo_loss",
    "implicit_reward",
    "ipo_loss",
    "kl_optimal_policy",
    "kto_loss",
    "kto_reference_point",
    "log_sigmoid",
]


def log_sigmoid(x: nn.Tensor) -> nn.Tensor:
    """``log sigmoid(x) = -log(1 + e^{-x})``, stable for large ``|x|``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> bool(abs(log_sigmoid(nn.Tensor(np.array([0.0]))).item() - np.log(0.5)) < 1e-12)
    True
    """
    zero = nn.Tensor(np.zeros(x.shape))
    return -nn.logsumexp(nn.stack([zero, -x], axis=-1), axis=-1)


def _margin(
    chosen: nn.Tensor,
    rejected: nn.Tensor,
    ref_chosen: npt.ArrayLike,
    ref_rejected: npt.ArrayLike,
) -> nn.Tensor:
    if chosen.shape != rejected.shape or chosen.ndim != 1:
        raise ValueError(f"need two (n,) tensors, not {chosen.shape} and {rejected.shape}")
    ref = np.asarray(ref_chosen, dtype=np.float64) - np.asarray(ref_rejected, dtype=np.float64)
    return chosen - rejected - ref


def dpo_loss(
    chosen: nn.Tensor,
    rejected: nn.Tensor,
    ref_chosen: npt.ArrayLike,
    ref_rejected: npt.ArrayLike,
    beta: float = 0.1,
) -> nn.Tensor:
    r"""Direct preference optimization (Rafailov et al. 2023).

    .. math::

        L = -\mathbb E\,\log\sigma\big(\beta h\big),\qquad
        h = \log\frac{\pi(y_w)}{\pi_{ref}(y_w)} - \log\frac{\pi(y_l)}{\pi_{ref}(y_l)}.

    This is the Bradley-Terry likelihood of the preferences with the implicit reward
    ``beta log(pi / pi_ref)``, so its minimizer is the KL-regularized optimum.

    Parameters
    ----------
    chosen, rejected
        ``(n,)`` policy log-probabilities of the preferred and the dispreferred responses.
    ref_chosen, ref_rejected
        The same under the reference policy.
    beta
        The KL coefficient.

    Raises
    ------
    ValueError
        Mismatched shapes, or ``beta`` not positive.

    References
    ----------
    R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning and C. Finn, "Direct
    preference optimization: your language model is secretly a reward model", *NeurIPS*,
    2023, eq. 7.
    """
    if beta <= 0:
        raise ValueError(f"beta must be positive, not {beta!r}")
    return -log_sigmoid(_margin(chosen, rejected, ref_chosen, ref_rejected) * beta).mean()


def ipo_loss(
    chosen: nn.Tensor,
    rejected: nn.Tensor,
    ref_chosen: npt.ArrayLike,
    ref_rejected: npt.ArrayLike,
    tau: float = 0.1,
) -> nn.Tensor:
    r"""Identity preference optimization: ``E (h - 1 / (2 tau))^2`` (Azar et al. 2023).

    Unlike DPO, the target margin is finite, so deterministic preferences do not push
    ``pi(y_l)`` to zero; ``tau`` plays the role of DPO's ``beta``.

    Raises
    ------
    ValueError
        Mismatched shapes, or ``tau`` not positive.

    References
    ----------
    M. G. Azar et al., "A general theoretical paradigm to understand learning from human
    preferences", arXiv:2310.12036, 2023, eq. 17.
    """
    if tau <= 0:
        raise ValueError(f"tau must be positive, not {tau!r}")
    h = _margin(chosen, rejected, ref_chosen, ref_rejected)
    return ((h - 1.0 / (2.0 * tau)) ** 2).mean()


def kto_reference_point(policy: npt.ArrayLike, reference: npt.ArrayLike) -> float:
    """KTO's reference point ``z0 = max(0, mean(log pi - log pi_ref))``.

    Computed on mismatched prompt-response pairs, detached (Ethayarajh et al. 2024).

    Examples
    --------
    >>> kto_reference_point([-1.0, -3.0], [-2.0, -2.0])
    0.0
    """
    diff = np.asarray(policy, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    return float(max(0.0, diff.mean()))


def kto_loss(
    policy: nn.Tensor,
    reference: npt.ArrayLike,
    desirable: npt.ArrayLike,
    beta: float = 0.1,
    z0: float = 0.0,
    lambda_d: float = 1.0,
    lambda_u: float = 1.0,
) -> nn.Tensor:
    r"""Kahneman-Tversky optimization from unpaired thumbs-up and thumbs-down labels.

    With :math:`r = \log\pi(y|x) - \log\pi_{ref}(y|x)`,

    .. math::

        v = \begin{cases}\lambda_D\,\sigma(\beta(r - z_0)) & y\ \text{desirable}\\
        \lambda_U\,\sigma(\beta(z_0 - r)) & y\ \text{undesirable}\end{cases},\qquad
        L = \mathbb E[\lambda_y - v].

    Raises
    ------
    ValueError
        Shapes differ, or ``beta`` is not positive.

    References
    ----------
    K. Ethayarajh, W. Xu, N. Muennighoff, D. Jurafsky and D. Kiela, "KTO: model alignment
    as prospect theoretic optimization", *ICML*, 2024, eq. 8.
    """
    if beta <= 0:
        raise ValueError(f"beta must be positive, not {beta!r}")
    good = np.asarray(desirable, dtype=bool)
    if good.shape != policy.shape:
        raise ValueError(f"desirable has shape {good.shape}, the log-probabilities {policy.shape}")
    r = policy - np.asarray(reference, dtype=np.float64)
    sign = np.where(good, 1.0, -1.0)
    lam = np.where(good, lambda_d, lambda_u)
    v = nn.sigmoid((r - z0) * (beta * sign)) * lam
    out: nn.Tensor = (nn.Tensor(lam) - v).mean()
    return out


def implicit_reward(
    policy: npt.ArrayLike, reference: npt.ArrayLike, beta: float = 0.1
) -> FloatArray:
    """DPO's implicit reward ``beta (log pi - log pi_ref)``.

    Examples
    --------
    >>> implicit_reward([-1.0], [-2.0], beta=0.5).tolist()
    [0.5]
    """
    out: FloatArray = beta * (np.asarray(policy, dtype=np.float64) - np.asarray(reference))
    return out


def kl_optimal_policy(reference: npt.ArrayLike, rewards: npt.ArrayLike, beta: float) -> FloatArray:
    r"""The maximizer of ``E_pi[r] - beta KL(pi || pi_ref)``: ``pi_ref e^{r / beta} / Z``.

    Parameters
    ----------
    reference
        ``(..., K)`` reference probabilities over ``K`` responses.
    rewards
        ``(..., K)`` rewards.
    beta
        The KL coefficient; ``beta -> 0`` puts all mass on the best response.

    Raises
    ------
    ValueError
        ``beta`` is not positive.

    Examples
    --------
    >>> kl_optimal_policy([0.5, 0.5], [0.0, np.log(3.0)], beta=1.0).round(6).tolist()
    [0.25, 0.75]

    References
    ----------
    J. Peters and S. Schaal, "Reinforcement learning by reward-weighted regression",
    *ICML*, 2007; Rafailov et al. (2023), eq. 4.
    """
    if beta <= 0:
        raise ValueError(f"beta must be positive, not {beta!r}")
    with np.errstate(divide="ignore"):
        z = np.log(np.asarray(reference, dtype=np.float64)) + np.asarray(rewards) / beta
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    out: FloatArray = p / p.sum(axis=-1, keepdims=True)
    return out
