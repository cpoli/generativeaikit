"""Progressive growing of GANs (Karras, Aila, Laine and Lehtinen 2018).

Training starts at a low resolution; each new block of layers is *faded in* while both
networks keep training. During the transition from ``r`` to ``2r`` the generator outputs

.. math::

    G_\\alpha(z) = (1 - \\alpha)\\, \\mathrm{up}\\big(\\mathrm{rgb}_r(h_r)\\big)
    + \\alpha\\, \\mathrm{rgb}_{2r}\\big(\\mathrm{block}(\\mathrm{up}(h_r))\\big),

with ``alpha`` rising linearly from 0 to 1, and the discriminator mirrors it with
average pooling. Real images are downsampled to the current resolution. A *minibatch
standard deviation* channel (sec. 3) appended before the discriminator's last layer
lets it see how varied a batch is.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import ProgressiveResult
from generativeaikit.adversarial.systems.losses import (
    discriminator_loss,
    generator_loss,
    leaky_relu,
)
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural import avg_pool

__all__ = [
    "ProgressiveDiscriminator",
    "ProgressiveGenerator",
    "avg_pool",
    "fade_in",
    "minibatch_stddev",
    "train_progressive",
]

Array = npt.NDArray[np.float64]


def fade_in(low: nn.Tensor, high: nn.Tensor, alpha: float) -> nn.Tensor:
    """``(1 - alpha) up(low) + alpha high`` for ``low`` at half the resolution of ``high``.

    Parameters
    ----------
    low : ~generativeaikit.neural.Tensor
        ``(B, C, H, W)`` images of the previous resolution.
    high : ~generativeaikit.neural.Tensor
        ``(B, C, 2H, 2W)`` images of the new resolution.
    alpha : float
        Weight of ``high``, in ``[0, 1]``.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        ``(B, C, 2H, 2W)`` blended images.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> fade_in(nn.Tensor(np.ones((1, 1, 1, 1))), nn.Tensor(np.zeros((1, 1, 2, 2))), 0.25).data
    array([[[[0.75, 0.75],
             [0.75, 0.75]]]])
    """
    _validation.probability(alpha, "alpha")
    return nn.upsample(low, 2) * (1.0 - alpha) + high * alpha


def minibatch_stddev(x: nn.Tensor) -> nn.Tensor:
    """Append one channel holding the batch's mean per-feature standard deviation.

    For ``x`` of shape ``(B, C, H, W)``: the standard deviation over the batch of each
    of the ``C H W`` features, averaged into one number and broadcast to a
    ``(B, 1, H, W)`` plane (Karras et al. 2018, sec. 3). A collapsed batch gets 0.

    Parameters
    ----------
    x : ~generativeaikit.neural.Tensor
        ``(B, C, H, W)`` feature maps of one batch.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        ``(B, C + 1, H, W)``, the new channel last.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> minibatch_stddev(nn.Tensor(np.ones((3, 2, 2, 2)))).shape
    (3, 3, 2, 2)
    """
    centred = x - nn.mean(x, axis=0, keepdims=True)
    std = (nn.mean(centred * centred, axis=0) + 1e-8) ** 0.5
    plane = nn.mean(std) * nn.Tensor(np.ones((x.shape[0], 1, *x.shape[2:])))
    return nn.concat([x, plane], axis=1)


class ProgressiveGenerator(nn.Module):
    """A generator that grows from 4x4 by doubling: one upsample-conv block per level.

    Parameters
    ----------
    latent_dim : int
        Dimension of ``z``.
    levels : int
        Number of resolutions ``4, 8, ..., 4 * 2**(levels - 1)``.
    channels : int
        Image channels.
    width : int
        Feature maps per block.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> G = ProgressiveGenerator(4, levels=2, width=4, rng=0)
    >>> G(nn.Tensor(np.zeros((2, 4))), level=1, alpha=0.5).shape
    (2, 1, 8, 8)
    """

    def __init__(
        self,
        latent_dim: int,
        levels: int = 2,
        channels: int = 1,
        width: int = 8,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(levels, "levels", minimum=1)
        gen = np.random.default_rng(rng)
        self.width = width
        self.project = nn.Linear(latent_dim, width * 16, rng=gen)
        self.base = nn.Conv2d(width, width, 3, padding=1, rng=gen)
        self.blocks = [nn.Conv2d(width, width, 3, padding=1, rng=gen) for _ in range(levels - 1)]
        self.to_rgb = [nn.Conv2d(width, channels, 1, rng=gen) for _ in range(levels)]

    def forward(self, z: nn.Tensor, level: int = 0, alpha: float = 1.0) -> nn.Tensor:
        """Generate images at one resolution.

        Parameters
        ----------
        z : ~generativeaikit.neural.Tensor
            ``(B, latent_dim)`` latents.
        level : int
            Resolution index, from 0 (4x4) to ``levels - 1``.
        alpha : float
            Fade-in weight of the newest block, in ``[0, 1]``; 1, the default, uses it fully.
            Ignored at level 0.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, channels, R, R)`` images with ``R = 4 * 2**level``; the output is linear
            (unbounded).
        """
        h = leaky_relu(self.project(z)).reshape(z.shape[0], self.width, 4, 4)
        h = leaky_relu(self.base(h))
        low = h
        for block in self.blocks[:level]:
            low = h
            h = leaky_relu(block(nn.upsample(h, 2)))
        out: nn.Tensor = self.to_rgb[level](h)
        if level == 0 or alpha >= 1:
            return out
        return fade_in(self.to_rgb[level - 1](low), out, alpha)


class ProgressiveDiscriminator(nn.Module):
    """The mirror of :class:`ProgressiveGenerator`: from-RGB, conv-and-pool blocks, stddev.

    Parameters
    ----------
    levels : int
        Number of resolutions, as in the generator.
    channels : int
        Image channels.
    width : int
        Feature maps per block.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> D = ProgressiveDiscriminator(levels=2, width=4, rng=0)
    >>> D(nn.Tensor(np.zeros((3, 1, 8, 8))), level=1, alpha=0.5).shape
    (3,)
    """

    def __init__(
        self,
        levels: int = 2,
        channels: int = 1,
        width: int = 8,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(levels, "levels", minimum=1)
        gen = np.random.default_rng(rng)
        self.from_rgb = [nn.Conv2d(channels, width, 1, rng=gen) for _ in range(levels)]
        self.blocks = [nn.Conv2d(width, width, 3, padding=1, rng=gen) for _ in range(levels - 1)]
        self.base = nn.Conv2d(width + 1, width, 3, padding=1, rng=gen)
        self.out = nn.Linear(width * 16, 1, rng=gen)

    def forward(self, x: nn.Tensor, level: int = 0, alpha: float = 1.0) -> nn.Tensor:
        """Score images at one resolution.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, channels, R, R)`` images with ``R = 4 * 2**level``.
        level : int
            Resolution index, from 0 (4x4) to ``levels - 1``.
        alpha : float
            Fade-in weight of the newest block, in ``[0, 1]``; 1, the default, uses it fully.
            Ignored at level 0.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B,)`` logits, positive for real.
        """
        h = leaky_relu(self.from_rgb[level](x))
        for i in range(level, 0, -1):
            h = avg_pool(leaky_relu(self.blocks[i - 1](h)))
            if i == level and alpha < 1:
                skip = leaky_relu(self.from_rgb[level - 1](avg_pool(x)))
                h = skip * (1.0 - alpha) + h * alpha
        h = leaky_relu(self.base(minibatch_stddev(h)))
        logits: nn.Tensor = self.out(h.reshape(x.shape[0], -1))
        return logits.reshape(-1)


def _downsample(images: Array, factor: int) -> Array:
    b, c, h, w = images.shape
    return images.reshape(b, c, h // factor, factor, w // factor, factor).mean(axis=(3, 5))


def train_progressive(
    images: npt.ArrayLike,
    latent_dim: int = 8,
    *,
    levels: int = 2,
    steps_per_phase: int = 200,
    batch: int = 32,
    width: int = 8,
    lr: float = 2e-3,
    eval_size: int = 16,
    seed: int = DEFAULT_SEED,
) -> ProgressiveResult:
    """Train from 4x4 up, with a fade-in phase and a stable phase per new level.

    Phases: stable at level 0, then for each new level a fade-in (``alpha`` rising
    linearly from 0 to 1) and a stable phase, each ``steps_per_phase`` long.

    Parameters
    ----------
    images : array_like
        Real images ``(n, C, R, R)`` in ``[0, 1]`` with ``R = 4 * 2**(levels - 1)``.
    latent_dim : int
        Dimension of ``z``.
    levels : int
        Number of resolutions.
    steps_per_phase : int
        Steps of each phase.
    batch : int
        Batch size.
    width : int
        Feature maps per block.
    lr : float
        Adam step size of both players, betas ``(0, 0.99)`` as in the paper.
    eval_size : int
        Size of the fixed latent batch sampled at the end of each resolution.
    seed : int
        Initialization, batches and latents.

    Returns
    -------
    ProgressiveResult

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).random((16, 1, 8, 8))
    >>> r = train_progressive(x, 4, levels=2, steps_per_phase=2, batch=4, eval_size=2)
    >>> r.resolution.tolist(), [s.shape for s in r.samples]
    ([4, 4, 8, 8, 8, 8], [(2, 1, 4, 4), (2, 1, 8, 8)])
    """
    real = np.asarray(images, dtype=np.float64)
    _validation.array(real, "images", ndim=4)
    for name, value in (
        ("levels", levels),
        ("steps_per_phase", steps_per_phase),
        ("batch", batch),
        ("eval_size", eval_size),
    ):
        _validation.integer(value, name, minimum=1)
    top = 4 * 2 ** (levels - 1)
    if real.shape[2:] != (top, top):
        raise ValueError(f"images must be {top}x{top} for {levels} levels")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    G = ProgressiveGenerator(latent_dim, levels, real.shape[1], width, rng=rng)
    D = ProgressiveDiscriminator(levels, real.shape[1], width, rng=rng)
    betas = (0.0, 0.99)
    opt_g = nn.Adam(G.parameters(), lr=lr, betas=betas)
    opt_d = nn.Adam(D.parameters(), lr=lr, betas=betas)
    fixed_z = nn.Tensor(np.random.default_rng(seed + 1).normal(size=(eval_size, latent_dim)))
    schedule: list[tuple[int, float]] = []
    for level in range(levels):
        if level:
            ramp = np.arange(1, steps_per_phase + 1) / steps_per_phase
            schedule += [(level, float(a)) for a in ramp]
        schedule += [(level, 1.0)] * steps_per_phase
    pyramid = [_downsample(real, 2 ** (levels - 1 - k)) for k in range(levels)]
    d_losses, g_losses = np.zeros(len(schedule)), np.zeros(len(schedule))
    samples = []
    for step, (level, alpha) in enumerate(schedule):
        x = pyramid[level][rng.integers(real.shape[0], size=batch)]
        if level and alpha < 1:  # real images fade between resolutions too (sec. A.1)
            low = np.repeat(np.repeat(_downsample(x, 2), 2, axis=2), 2, axis=3)
            x = (1 - alpha) * low + alpha * x
        z = nn.Tensor(rng.normal(size=(batch, latent_dim)))
        fake = G(z, level, alpha)
        d_loss = discriminator_loss(
            D(nn.Tensor(x), level, alpha), D(nn.Tensor(fake.data), level, alpha)
        )
        D.zero_grad()
        d_loss.backward()
        opt_d.step()
        g_loss = generator_loss(D(fake, level, alpha), "nonsaturating")
        G.zero_grad()
        g_loss.backward()
        opt_g.step()
        d_losses[step], g_losses[step] = d_loss.item(), g_loss.item()
        if step == len(schedule) - 1 or schedule[step + 1][0] != level:
            with nn.no_grad():
                samples.append(G(fixed_z, level).data)
    return ProgressiveResult(
        d_losses=d_losses,
        g_losses=g_losses,
        resolution=np.array([4 * 2**lv for lv, _ in schedule], dtype=np.int64),
        alpha=np.array([a for _, a in schedule]),
        samples=tuple(samples),
    )
