"""Continued pretraining without forgetting: elastic weight consolidation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.pretraining.core.base import FloatArray, IntArray
from generativeaikit.pretraining.systems.objectives import causal_lm, objective_loss

__all__ = ["ewc_penalty", "fisher_diagonal"]


def fisher_diagonal(model: nn.Module, ids: IntArray) -> dict[str, FloatArray]:
    """Mean squared gradient of the log-likelihood of each window, per weight.

    .. math::

       F_i = \\frac1N \\sum_{n=1}^N
       \\left( \\frac{\\partial \\log p(x_n)}{\\partial \\theta_i} \\right)^2

    This is the empirical Fisher information, with the observed text in place of samples
    from the model.

    Parameters
    ----------
    model
        Language model trained on the old data. Its gradients are cleared.
    ids
        ``(N, L)`` windows of the old data. Each is one sequence :math:`x_n`, with its
        log-likelihood summed over the ``L - 1`` predicted tokens.

    Returns
    -------
    dict of str to numpy.ndarray
        One non-negative array per named parameter, shaped like it.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.forgetting import fisher_diagonal
    >>> m = generativeaikit.pretraining.TinyTransformer(5, 8, 1, 2, 4, seed=0)
    >>> F = fisher_diagonal(m, np.array([[1, 2, 3, 4], [4, 3, 2, 1]]))
    >>> bool(F["tok.weight"][0].sum() == 0), bool(F["tok.weight"][1].sum() > 0)
    (True, True)
    """
    _validation.array(ids, "ids", ndim=2, kind="iu")
    out = {name: np.zeros(p.shape) for name, p in model.named_parameters()}
    for row in ids:
        model.zero_grad()
        (objective_loss(model, causal_lm(row[None])) * float(len(row) - 1)).backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                out[name] += np.asarray(p.grad, dtype=np.float64) ** 2 / len(ids)
    model.zero_grad()
    return out


def ewc_penalty(
    model: nn.Module,
    anchor: Mapping[str, FloatArray],
    fisher: Mapping[str, FloatArray],
    strength: float,
) -> nn.Tensor:
    """Quadratic pull towards the old weights, stiffer where the old data cares more.

    .. math::

       \\frac{\\lambda}{2} \\sum_i F_i (\\theta_i - \\theta_i^*)^2

    Parameters
    ----------
    model
        The model being trained on new data.
    anchor
        Old weights :math:`\\theta^*`, from ``state_dict``.
    fisher
        Importance :math:`F` of each weight, from :func:`fisher_diagonal`. All ones give
        plain L2 regularization towards the old weights.
    strength
        The factor :math:`\\lambda`.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar penalty, to add to the loss on the new data.

    References
    ----------
    J. Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks",
    *PNAS* 114, 3521, 2017, eq. 3.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.forgetting import ewc_penalty
    >>> m = generativeaikit.neural.Linear(2, 1, bias=False, rng=0)
    >>> old = {"weight": m.weight.data - 1.0}
    >>> round(ewc_penalty(m, old, {"weight": np.array([[1.0], [3.0]])}, 2.0).item(), 6)
    4.0
    """
    _validation.positive(strength, "strength")
    total = nn.Tensor(np.zeros(()))
    for name, p in model.named_parameters():
        if name not in anchor or name not in fisher:
            raise ValueError(f"no anchor or Fisher information for {name!r}")
        d = p - anchor[name]
        total = total + (d * d * fisher[name]).sum()
    return total * (strength / 2)
