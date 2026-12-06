"""Adversarial losses on discriminator logits, built from :mod:`generativeaikit.neural` ops.

Every loss takes the discriminator's raw outputs (logits for the probabilistic losses,
critic values for the Wasserstein loss) on a real and a generated batch, and returns a
scalar :class:`~generativeaikit.neural.Tensor` that the player concerned *minimizes*.
"""

from __future__ import annotations

from generativeaikit import neural as nn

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


def abs_(x: nn.Tensor) -> nn.Tensor:
    """``|x|`` as ``relu(x) + relu(-x)``, so the engine can differentiate it.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> abs_(nn.Tensor([-2.0, 3.0])).data.tolist()
    [2.0, 3.0]
    """
    return nn.relu(x) + nn.relu(-x)


def softplus(x: nn.Tensor) -> nn.Tensor:
    """The stable ``log(1 + exp(x)) = relu(x) + log(1 + exp(-|x|))``.

    ``-log sigmoid(t) = softplus(-t)`` and ``-log(1 - sigmoid(t)) = softplus(t)``, so the
    cross-entropy losses of a GAN are softplus terms on the logits.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> bool(np.isclose(softplus(nn.Tensor([0.0])).item(), np.log(2)))
    True
    >>> softplus(nn.Tensor([800.0])).item()
    800.0
    """
    return nn.relu(x) + nn.log(1.0 + nn.exp(-abs_(x)))


def leaky_relu(x: nn.Tensor, slope: float = 0.2) -> nn.Tensor:
    """``max(x, slope x)`` for ``0 <= slope < 1``, as ``relu(x) - slope relu(-x)``.

    The DCGAN discriminator activation (Radford et al. 2016; Maas et al. 2013).

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> leaky_relu(nn.Tensor([-1.0, 2.0])).data.tolist()
    [-0.2, 2.0]
    """
    return nn.relu(x) - slope * nn.relu(-x)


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
