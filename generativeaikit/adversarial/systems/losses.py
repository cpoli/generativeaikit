"""Adversarial losses on discriminator logits, built from :mod:`generativeaikit.neural` ops.

Every loss takes the discriminator's raw outputs (logits for the probabilistic losses,
critic values for the Wasserstein loss) on a real and a generated batch, and returns a
scalar :class:`~generativeaikit.neural.Tensor` that the player concerned *minimizes*.
"""

from __future__ import annotations

from generativeaikit import neural as nn
from generativeaikit.neural import leaky_relu, softplus

__all__ = [
    "LOSSES",
    "abs_",
    "discriminator_loss",
    "generator_loss",
    "leaky_relu",
    "softplus",
]

LOSSES = ("minimax", "nonsaturating", "wasserstein", "hinge")
"""tuple of str: The adversarial losses that :func:`discriminator_loss` knows."""


abs_ = nn.abs
"""The engine's :func:`generativeaikit.neural.abs`, under its older name here."""


def _check(loss: str) -> None:
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}")


def discriminator_loss(real: nn.Tensor, fake: nn.Tensor, loss: str = "nonsaturating") -> nn.Tensor:
    """The loss the discriminator minimizes on logits ``real`` and ``fake``.

    Parameters
    ----------
    real, fake : ~generativeaikit.neural.Tensor
        Discriminator outputs on a real and a generated batch.
    loss : {"minimax", "nonsaturating", "wasserstein", "hinge"}
        ``minimax`` and ``nonsaturating`` share the cross-entropy loss
        ``-E log D(x) - E log(1 - D(G(z)))`` of Goodfellow et al. (2014);
        ``wasserstein`` is the critic loss ``E f(G(z)) - E f(x)`` of Arjovsky et al.
        (2017); ``hinge`` is ``E relu(1 - f(x)) + E relu(1 + f(G(z)))`` (Lim and Ye
        2017; Miyato et al. 2018).

    Returns
    -------
    ~generativeaikit.neural.Tensor
        A scalar.

    Raises
    ------
    ValueError
        Unknown ``loss``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> zero = nn.Tensor(np.zeros(4))
    >>> bool(np.isclose(discriminator_loss(zero, zero).item(), 2 * np.log(2)))
    True
    """
    _check(loss)
    if loss == "wasserstein":
        return nn.mean(fake) - nn.mean(real)
    if loss == "hinge":
        return nn.mean(nn.relu(1.0 - real)) + nn.mean(nn.relu(1.0 + fake))
    return nn.mean(softplus(-real)) + nn.mean(softplus(fake))


def generator_loss(fake: nn.Tensor, loss: str = "nonsaturating") -> nn.Tensor:
    """The loss the generator minimizes on the discriminator's outputs ``fake``.

    Parameters
    ----------
    fake : ~generativeaikit.neural.Tensor
        Discriminator outputs on a generated batch.
    loss : {"minimax", "nonsaturating", "wasserstein", "hinge"}
        ``minimax`` is ``E log(1 - D(G(z)))``, which saturates when the discriminator
        wins; ``nonsaturating`` is the ``-E log D(G(z))`` that Goodfellow et al. (2014,
        sec. 3) recommend instead; ``wasserstein`` and ``hinge`` are ``-E f(G(z))``.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        A scalar.

    Raises
    ------
    ValueError
        Unknown ``loss``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> bool(np.isclose(generator_loss(nn.Tensor([0.0]), "minimax").item(), -np.log(2)))
    True
    """
    _check(loss)
    if loss == "minimax":
        return -nn.mean(softplus(fake))
    if loss == "nonsaturating":
        return nn.mean(softplus(-fake))
    return -nn.mean(fake)
