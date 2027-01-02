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

LOSSES = ("minimax", "nonsaturating", "wasserstein", "hinge", "least_squares", "relativistic")
"""tuple of str: The adversarial losses that :func:`discriminator_loss` knows."""


abs_ = nn.abs
"""The engine's :func:`generativeaikit.neural.abs`, under its older name here."""


def _check(loss: str) -> None:
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}")


def _paired(winner: nn.Tensor, loser: nn.Tensor) -> nn.Tensor:
    if winner.shape != loser.shape:
        raise ValueError("the relativistic loss pairs real and fake outputs of equal shape")
    return nn.mean(softplus(loser - winner))


def discriminator_loss(real: nn.Tensor, fake: nn.Tensor, loss: str = "nonsaturating") -> nn.Tensor:
    """The loss the discriminator minimizes on logits ``real`` and ``fake``.

    Parameters
    ----------
    real, fake : ~generativeaikit.neural.Tensor
        Discriminator outputs on a real and a generated batch.
    loss : {"minimax", "nonsaturating", "wasserstein", "hinge", "least_squares", "relativistic"}
        ``minimax`` and ``nonsaturating`` share the cross-entropy loss
        ``-E log D(x) - E log(1 - D(G(z)))`` of Goodfellow et al. (2014);
        ``wasserstein`` is the critic loss ``E f(G(z)) - E f(x)`` of Arjovsky et al.
        (2017); ``hinge`` is ``E relu(1 - f(x)) + E relu(1 + f(G(z)))`` (Lim and Ye
        2017; Miyato et al. 2018); ``least_squares`` is
        ``E (f(x) - 1)^2 / 2 + E f(G(z))^2 / 2`` (Mao et al. 2017, eq. 9);
        ``relativistic`` is ``E softplus(-(f(x) - f(G(z))))``, which scores each real
        sample against the generated one in the same row (Jolicoeur-Martineau 2019).

    Returns
    -------
    ~generativeaikit.neural.Tensor
        A scalar.

    Raises
    ------
    ValueError
        Unknown ``loss``, or a relativistic loss on batches of different shapes.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> zero = nn.Tensor(np.zeros(4))
    >>> bool(np.isclose(discriminator_loss(zero, zero).item(), 2 * np.log(2)))
    True
    """
    _check(loss)
    if loss == "relativistic":
        return _paired(real, fake)
    if loss == "wasserstein":
        return nn.mean(fake) - nn.mean(real)
    if loss == "hinge":
        return nn.mean(nn.relu(1.0 - real)) + nn.mean(nn.relu(1.0 + fake))
    if loss == "least_squares":
        return 0.5 * nn.mean((real - 1.0) ** 2) + 0.5 * nn.mean(fake**2)
    return nn.mean(softplus(-real)) + nn.mean(softplus(fake))


def generator_loss(
    fake: nn.Tensor, loss: str = "nonsaturating", real: nn.Tensor | None = None
) -> nn.Tensor:
    """The loss the generator minimizes on the discriminator's outputs ``fake``.

    Parameters
    ----------
    fake : ~generativeaikit.neural.Tensor
        Discriminator outputs on a generated batch.
    loss : {"minimax", "nonsaturating", "wasserstein", "hinge", "least_squares", "relativistic"}
        ``minimax`` is ``E log(1 - D(G(z)))``, which saturates when the discriminator
        wins; ``nonsaturating`` is the ``-E log D(G(z))`` that Goodfellow et al. (2014,
        sec. 3) recommend instead; ``wasserstein`` and ``hinge`` are ``-E f(G(z))``;
        ``least_squares`` is ``E (f(G(z)) - 1)^2 / 2``; ``relativistic`` is
        ``E softplus(-(f(G(z)) - f(x)))``, the discriminator's loss with the roles swapped.
    real : ~generativeaikit.neural.Tensor, optional
        Discriminator outputs on a real batch, used (and required) by ``relativistic`` only.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        A scalar.

    Raises
    ------
    ValueError
        Unknown ``loss``, or a relativistic loss without ``real`` outputs of the same shape.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> bool(np.isclose(generator_loss(nn.Tensor([0.0]), "minimax").item(), -np.log(2)))
    True
    """
    _check(loss)
    if loss == "relativistic":
        if real is None:
            raise ValueError("the relativistic generator loss needs the real outputs")
        return _paired(fake, real)
    if loss == "minimax":
        return -nn.mean(softplus(fake))
    if loss == "nonsaturating":
        return nn.mean(softplus(-fake))
    if loss == "least_squares":
        return 0.5 * nn.mean((fake - 1.0) ** 2)
    return -nn.mean(fake)
