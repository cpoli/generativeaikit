"""Weak-to-strong generalization: training a strong model on a weaker one's labels.

People will have to supervise models that know more than they do. The analogy studied here
replaces the people by a weak model: how much of a strong model's ability can its labels,
mistakes included, bring out?
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

__all__ = ["confidence_loss", "performance_gap_recovered"]


def performance_gap_recovered(weak: float, student: float, ceiling: float) -> float:
    r"""Share of the gap between weak supervisor and strong ceiling that the student closes.

    .. math::

       \text{PGR} = \frac{\text{student} - \text{weak}}{\text{ceiling} - \text{weak}}

    Parameters
    ----------
    weak
        Accuracy of the weak supervisor.
    student
        Accuracy of the strong model trained on the weak labels.
    ceiling
        Accuracy of the strong model trained on the true labels.

    Returns
    -------
    float
        0 if the student only matches its supervisor, 1 if weak labels did as well as true
        ones; negative if the student is worse than its supervisor.

    Raises
    ------
    ValueError
        ``ceiling`` does not exceed ``weak``.

    References
    ----------
    Burns et al., "Weak-to-strong generalization: eliciting strong capabilities with weak
    supervision" (2023), arXiv:2312.09390.

    Examples
    --------
    >>> from generativeaikit.alignment import performance_gap_recovered
    >>> round(performance_gap_recovered(0.6, 0.75, 0.9), 6)
    0.5
    """
    if ceiling <= weak:
        raise ValueError(f"the ceiling {ceiling!r} must exceed the weak accuracy {weak!r}")
    return (student - weak) / (ceiling - weak)


def confidence_loss(logits: nn.Tensor, weak: npt.ArrayLike, alpha: float = 0.5) -> nn.Tensor:
    r"""Cross-entropy to the weak labels, mixed with one to the student's own predictions.

    .. math::

       \mathcal{L} = (1 - \alpha)\, \mathrm{CE}\big(f(x), f_w(x)\big)
                     + \alpha\, \mathrm{CE}\big(f(x), \hat f_t(x)\big)

    for a binary task. :math:`\hat f_t` hardens the student's probability at a threshold
    :math:`t` chosen per batch so that the hardened labels have the class balance of the
    weak ones, which keeps the student from calling everything one class.

    Parameters
    ----------
    logits : generativeaikit.neural.Tensor
        Shape (n,). The student's log-odds of class 1.
    weak : array_like
        Shape (n,). The supervisor's probabilities, or hard labels, of class 1.
    alpha
        Weight of the student's own predictions, in [0, 1]; 0 is plain imitation.

    Returns
    -------
    generativeaikit.neural.Tensor
        The scalar loss. No gradient flows through the hardened labels.

    Raises
    ------
    ValueError
        The shapes differ, or ``alpha`` lies outside [0, 1].

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.alignment import confidence_loss
    >>> z, weak = nn.Tensor([2.0, -2.0]), [0.0, 1.0]
    >>> [round(confidence_loss(z, weak, alpha).item(), 3) for alpha in (0.0, 0.5, 1.0)]
    [2.127, 1.127, 0.127]
    """
    y = np.asarray(weak, dtype=np.float64)
    if logits.ndim != 1 or y.shape != logits.shape:
        raise ValueError(f"need (n,) logits and labels, not {logits.shape} and {y.shape}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], not {alpha!r}")
    ones = round(float((y > 0.5).sum()))
    own = np.zeros_like(y)
    own[np.argsort(-logits.data, kind="stable")[:ones]] = 1.0
    target = (1.0 - alpha) * y + alpha * own
    zero = nn.Tensor(np.zeros(logits.shape))
    softplus = nn.logsumexp(nn.stack([zero, logits], axis=-1), axis=-1)
    out: nn.Tensor = (softplus - logits * target).mean()
    return out
