"""Adversarially learned inference: BiGAN and ALI (Donahue et al. 2016; Dumoulin et al. 2016).

A GAN has no way back from a sample to its latent. BiGAN and ALI train an encoder ``E``
with the generator, and show the discriminator *pairs*:

.. math::

    \\min_{G, E} \\max_D \\; E_x[\\log D(x, E(x))] + E_z[\\log(1 - D(G(z), z))].

At the optimum the two joint distributions are equal. For deterministic maps this is only
possible when ``E`` inverts ``G``, although no reconstruction error is ever computed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import BiGANResult
from generativeaikit.adversarial.systems.losses import discriminator_loss
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["train_bigan"]


def train_bigan(
    generator: nn.Module,
    encoder: nn.Module,
    discriminator: nn.Module,
    sample_real: Callable[[np.random.Generator, int], Any],
    latent_dim: int,
    *,
    steps: int = 2000,
    batch: int = 128,
    lr: float = 1e-3,
    lr_d: float | None = None,
    seed: int = DEFAULT_SEED,
) -> BiGANResult:
    """Train a generator and an encoder against a discriminator of ``(x, z)`` pairs.

    The generator and the encoder minimize the cross-entropy with swapped labels, the
    non-saturating form that both papers use in practice.

    Parameters
    ----------
    generator : ~generativeaikit.neural.Module
        Maps ``(B, latent_dim)`` standard normal latents to ``(B, d)`` samples.
    encoder : ~generativeaikit.neural.Module
        Maps ``(B, d)`` samples to ``(B, latent_dim)`` latents.
    discriminator : ~generativeaikit.neural.Module
        Maps ``(B, d + latent_dim)`` pairs to ``(B,)`` logits, positive for ``(x, E(x))``.
    sample_real : callable
        ``sample_real(rng, batch)`` returns a ``(batch, d)`` real batch.
    latent_dim : int
        Dimension of the latent.
    steps : int
        Alternating steps.
    batch : int
        Batch size.
    lr : float
        Adam learning rate of the generator and the encoder.
    lr_d : float, optional
        Learning rate of the discriminator; `lr` by default.
    seed : int
        Seed of the batches and latents.

    Returns
    -------
    BiGANResult

    Examples
    --------
    >>> from generativeaikit import adversarial as adv
    >>> from generativeaikit import neural as nn
    >>> G, E = nn.MLP([2, 8, 2], "relu", rng=0), nn.MLP([2, 8, 2], "relu", rng=1)
    >>> D = adv.Critic([4, 8, 1], rng=2)
    >>> train_bigan(G, E, D, adv.mixture_sampler(), 2, steps=3).d_losses.shape
    (3,)
    """
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    rng = np.random.default_rng(seed)
    betas = (0.5, 0.999)
    opt_ge = nn.Adam([*generator.parameters(), *encoder.parameters()], lr=lr, betas=betas)
    opt_d = nn.Adam(discriminator.parameters(), lr=lr if lr_d is None else lr_d, betas=betas)

    def pairs() -> tuple[nn.Tensor, nn.Tensor]:
        x = nn.Tensor(np.asarray(sample_real(rng, batch), dtype=float))
        z = nn.Tensor(rng.normal(size=(batch, latent_dim)))
        return nn.concat([x, encoder(x)], axis=1), nn.concat([generator(z), z], axis=1)

    d_losses, ge_losses = np.zeros(steps), np.zeros(steps)
    for step in range(steps):
        encoded, generated = pairs()
        d_loss = discriminator_loss(
            discriminator(encoded.detach()), discriminator(generated.detach())
        )
        discriminator.zero_grad()
        d_loss.backward()
        opt_d.step()
        encoded, generated = pairs()
        ge_loss = discriminator_loss(discriminator(generated), discriminator(encoded))
        generator.zero_grad()
        encoder.zero_grad()
        ge_loss.backward()
        opt_ge.step()
        d_losses[step], ge_losses[step] = d_loss.item(), ge_loss.item()
    return BiGANResult(d_losses=d_losses, ge_losses=ge_losses)
