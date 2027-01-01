"""InfoGAN: interpretable codes from a mutual-information bound (Chen et al. 2016).

The generator gets noise ``z`` and a latent code ``c``. Nothing in the GAN game makes it
use ``c``, so InfoGAN adds a reward for the mutual information between the code and the
sample, through the variational lower bound of Barber and Agakov (2003)

.. math::

    I(c; G(z, c)) \\ge E[\\log Q(c | G(z, c))] + H(c),

where the recognition network ``Q`` is trained together with the generator. The bound is
tight when ``Q`` is the true posterior of the code.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import InfoGANResult
from generativeaikit.adversarial.systems.losses import discriminator_loss, generator_loss
from generativeaikit.adversarial.utils import one_hot
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["code_information", "information_bound", "train_infogan"]

Array = npt.NDArray[np.float64]


def information_bound(logits: nn.Tensor, codes: npt.ArrayLike) -> nn.Tensor:
    """The bound ``log K + E log Q(c | x)`` for a uniform code with ``K`` values, in nats.

    Parameters
    ----------
    logits : ~generativeaikit.neural.Tensor
        ``(B, K)`` outputs of the recognition network on generated samples.
    codes : array_like of int
        ``(B,)`` codes that generated them.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        A scalar, at most ``log K``. It is negative when ``Q`` is worse than a guess.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> blind = information_bound(nn.Tensor(np.zeros((4, 3))), [0, 1, 2, 0])
    >>> bool(np.isclose(blind.item(), 0.0, atol=1e-12))
    True
    """
    return float(np.log(logits.shape[1])) - nn.cross_entropy(
        logits, np.asarray(codes, dtype=np.int64)
    )


def code_information(codes: npt.ArrayLike, modes: npt.ArrayLike) -> float:
    """Empirical mutual information between two discrete variables, in nats.

    Parameters
    ----------
    codes, modes : array_like of int
        ``(N,)`` paired values from 0, for example the code and the mode of each sample.

    Returns
    -------
    float
        The plug-in estimate, which is biased upwards by about
        ``(K_codes - 1) (K_modes - 1) / (2 N)``.

    Raises
    ------
    ValueError
        The two arrays are empty or differ in shape.

    Examples
    --------
    >>> import numpy as np
    >>> bool(np.isclose(code_information([0, 0, 1, 1], [1, 1, 0, 0]), np.log(2)))
    True
    """
    a, b = np.asarray(codes, dtype=np.int64), np.asarray(modes, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("codes and modes must be non-empty (N,) arrays of equal length")
    joint = np.zeros((int(np.max(a)) + 1, int(np.max(b)) + 1))
    np.add.at(joint, (a, b), 1 / len(a))
    independent = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    seen = joint > 0
    return float(np.sum(joint[seen] * np.log(joint[seen] / independent[seen])))


def train_infogan(
    generator: nn.Module,
    discriminator: nn.Module,
    recognizer: nn.Module,
    sample_real: Callable[[np.random.Generator, int], Any],
    noise_dim: int,
    num_codes: int,
    *,
    weight: float = 1.0,
    steps: int = 1000,
    batch: int = 128,
    lr_g: float = 1e-3,
    lr_d: float = 1e-3,
    sample_size: int = 1024,
    seed: int = DEFAULT_SEED,
) -> InfoGANResult:
    """Train a GAN whose generator keeps a uniform categorical code readable.

    The recognition network is separate here; the paper lets it share all but the last
    layer with the discriminator.

    Parameters
    ----------
    generator : ~generativeaikit.neural.Module
        Maps ``(B, noise_dim + num_codes)`` (noise, then the one-hot code) to samples.
    discriminator : ~generativeaikit.neural.Module
        Maps samples to ``(B,)`` logits.
    recognizer : ~generativeaikit.neural.Module
        The network ``Q``: maps samples to ``(B, num_codes)`` logits.
    sample_real : callable
        ``sample_real(rng, batch)`` returns a real batch.
    noise_dim : int
        Dimension of the normal noise ``z``.
    num_codes : int
        Number ``K`` of code values.
    weight : float
        The factor ``lambda`` of the information bound in the generator's loss. With 0 the
        recognizer still learns, but the generator does not hear from it: a plain GAN.
    steps : int
        Alternating steps.
    batch : int
        Batch size.
    lr_g, lr_d : float
        Adam learning rates; the recognizer uses ``lr_g``.
    sample_size : int
        Number of samples drawn at the end, with codes ``0, 1, ..., K - 1, 0, ...``.
    seed : int
        Seed of the batches, noise and codes.

    Returns
    -------
    InfoGANResult

    Examples
    --------
    >>> from generativeaikit import adversarial as adv
    >>> from generativeaikit import neural as nn
    >>> G, D = adv.mlp_generator(2 + 4, hidden=8), adv.Critic([2, 8, 1], rng=1)
    >>> Q = nn.MLP([2, 8, 4], "relu", rng=2)
    >>> r = train_infogan(G, D, Q, adv.mixture_sampler(4), 2, 4, steps=3, sample_size=8)
    >>> r.samples.shape, r.codes.tolist()
    ((8, 2), [0, 1, 2, 3, 0, 1, 2, 3])
    """
    for name, value in (("steps", steps), ("batch", batch), ("num_codes", num_codes)):
        _validation.integer(value, name, minimum=1)
    rng = np.random.default_rng(seed)
    betas = (0.5, 0.999)
    opt_g = nn.Adam(generator.parameters(), lr=lr_g, betas=betas)
    opt_q = nn.Adam(recognizer.parameters(), lr=lr_g, betas=betas)
    opt_d = nn.Adam(discriminator.parameters(), lr=lr_d, betas=betas)

    def generate(codes: npt.NDArray[np.int64]) -> nn.Tensor:
        z = rng.normal(size=(len(codes), noise_dim))
        out: nn.Tensor = generator(nn.Tensor(np.hstack([z, one_hot(codes, num_codes)])))
        return out

    d_losses, g_losses, bounds = np.zeros(steps), np.zeros(steps), np.zeros(steps)
    for step in range(steps):
        x = nn.Tensor(np.asarray(sample_real(rng, batch), dtype=float))
        fake = generate(rng.integers(num_codes, size=batch)).detach()
        d_loss = discriminator_loss(discriminator(x), discriminator(fake))
        discriminator.zero_grad()
        d_loss.backward()
        opt_d.step()
        codes = rng.integers(num_codes, size=batch)
        out = generate(codes)
        g_loss = generator_loss(discriminator(out))
        # Q always maximizes the bound; `weight` scales only what reaches the generator.
        seen = nn.Tensor.from_op(out.data, (out,), lambda g: (weight * g,))
        bound = information_bound(recognizer(seen), codes)
        generator.zero_grad()
        recognizer.zero_grad()
        (g_loss - bound).backward()
        opt_g.step()
        opt_q.step()
        d_losses[step], g_losses[step], bounds[step] = d_loss.item(), g_loss.item(), bound.item()
    codes = np.arange(sample_size) % num_codes
    return InfoGANResult(
        d_losses=d_losses,
        g_losses=g_losses,
        information=bounds,
        samples=generate(codes).data.copy(),
        codes=codes,
    )
