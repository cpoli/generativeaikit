"""A continuous latent diffusion language model in miniature (Cola DLM, 2026).

Text is compressed by a VAE into a continuous latent, a Gaussian diffusion prior is
trained on those latents, and sampled latents are decoded back to tokens. Cola DLM uses a
block-causal DiT prior over a sequence of latent blocks; here a sequence is one block and
the prior is an MLP (:class:`~generativeaikit.diffusion.ScoreMLP`).

References
----------
Guo, Zhao, Zhao et al. (2026). Continuous latent diffusion language model.
arXiv:2605.06548.
Kingma, D. P. & Welling, M. (2014). Auto-encoding variational Bayes. ICLR.
arXiv:1312.6114.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, IntArray, NoiseSchedule
from generativeaikit.diffusion.systems.ddim import ddim_sample
from generativeaikit.diffusion.systems.networks import TextVAE
from generativeaikit.diffusion.systems.schedules import EpsFn

__all__ = ["decode_latents", "encode_latents", "latent_kl", "latent_sample", "vae_loss"]


def latent_kl(mu: nn.Tensor, logvar: nn.Tensor) -> nn.Tensor:
    """``KL(N(mu, diag e^logvar) || N(0, I))`` averaged over rows; never negative.

    Parameters
    ----------
    mu : Tensor
        Means, shape ``(n, latent)``.
    logvar : Tensor
        Log-variances, shape ``(n, latent)``.

    Returns
    -------
    Tensor
        Scalar divergence in nats, summed over the latent and averaged over the rows.

    Examples
    --------
    >>> latent_kl(nn.Tensor(np.zeros((3, 2))), nn.Tensor(np.zeros((3, 2)))).item()
    0.0
    """
    kl = (mu**2 + nn.exp(logvar) - logvar - 1.0).sum(axis=1) * 0.5
    out: nn.Tensor = kl.mean()
    return out


def vae_loss(vae: TextVAE, ids: IntArray, rng: np.random.Generator, beta: float = 0.1) -> nn.Tensor:
    """``CE(decode(z), ids) + beta KL`` with ``z = mu + e^{logvar/2} eps`` (reparameterized).

    A small ``beta`` keeps the latent informative; the cross-entropy is per token.

    Parameters
    ----------
    vae : TextVAE
        Autoencoder to train.
    ids : ndarray
        Batch of tokens, integers, shape ``(n, L)``.
    rng : numpy.random.Generator
        Source of the latent noise.
    beta : float, default 0.1
        Weight of the KL term.

    Returns
    -------
    Tensor
        Scalar loss, in nats.

    Examples
    --------
    >>> vae = TextVAE(4, 6, latent=3, hidden=16, rng=0)
    >>> ids = np.random.default_rng(0).integers(0, 4, (8, 6))
    >>> vae_loss(vae, ids, np.random.default_rng(0)).shape
    ()
    """
    mu, logvar = vae.encode(ids)
    z = mu + nn.exp(logvar * 0.5) * rng.standard_normal(mu.shape)
    out: nn.Tensor = nn.cross_entropy(vae.decode(z), ids) + latent_kl(mu, logvar) * beta
    return out


def encode_latents(vae: TextVAE, ids: IntArray) -> FloatArray:
    """The posterior means ``(n, latent)``: the data of the diffusion prior.

    Parameters
    ----------
    vae : TextVAE
        Trained autoencoder.
    ids : ndarray
        Tokens, integers, shape ``(n, L)``.

    Returns
    -------
    ndarray
        Latents, shape ``(n, latent)``. No gradients are recorded.
    """
    with nn.no_grad():
        out: FloatArray = vae.encode(ids)[0].data
    return out


def decode_latents(vae: TextVAE, z: FloatArray) -> IntArray:
    """Greedy (argmax) decoding of latents to ``(n, L)`` tokens.

    Parameters
    ----------
    vae : TextVAE
        Trained autoencoder.
    z : ndarray
        Latents, shape ``(n, latent)``.

    Returns
    -------
    ndarray
        Tokens, integers, shape ``(n, L)``.
    """
    with nn.no_grad():
        out: IntArray = vae.decode(nn.Tensor(z)).data.argmax(-1).astype(np.int64)
    return out


def latent_sample(
    eps_fn: EpsFn,
    vae: TextVAE,
    schedule: NoiseSchedule,
    n: int,
    mean: FloatArray,
    std: FloatArray,
    rng: np.random.Generator,
) -> IntArray:
    """DDIM-sample normalized latents with the prior, rescale by ``mean``/``std``, decode.

    Parameters
    ----------
    eps_fn : callable
        Noise predictor ``eps(z_t, t)`` of the prior trained on normalized latents.
    vae : TextVAE
        Trained autoencoder.
    schedule : NoiseSchedule
        Forward process of the prior.
    n : int
        Number of sequences.
    mean : ndarray
        Mean of the training latents, shape ``(latent,)``.
    std : ndarray
        Standard deviation of the training latents, shape ``(latent,)``.
    rng : numpy.random.Generator
        Source of the starting noise; the sampler itself is deterministic.

    Returns
    -------
    ndarray
        Sampled tokens, integers, shape ``(n, L)``.
    """
    z = ddim_sample(eps_fn, rng.standard_normal((n, vae.latent)), schedule).x
    return decode_latents(vae, z * std + mean)
