"""Image-to-image translation: pix2pix (Isola et al. 2017) and CycleGAN (Zhu et al. 2017).

**pix2pix** trains a conditional GAN on aligned pairs ``(x, y)``. The generator
minimizes an adversarial term plus an L1 term,

.. math::

    G^* = \\arg\\min_G \\max_D \\; \\mathcal{L}_{cGAN}(G, D) + \\lambda \\,
    \\mathbb{E}_{x, y} \\| y - G(x) \\|_1 ,

with a U-Net generator (skip connections from encoder to decoder) and a *PatchGAN*
discriminator that classifies every ``N x N`` patch of ``(x, y)`` as real or fake, so
the L1 term handles low frequencies and the GAN term local texture.

**CycleGAN** has no pairs: two generators ``G: X -> Y`` and ``F: Y -> X`` are each
trained against a discriminator of their target domain, and a cycle-consistency term
``lambda (|F(G(x)) - x|_1 + |G(F(y)) - y|_1)`` stops them from mapping every input to
the same plausible output.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import CycleResult, TranslationResult
from generativeaikit.adversarial.systems.losses import (
    discriminator_loss,
    generator_loss,
    leaky_relu,
)
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "PatchDiscriminator",
    "UNet",
    "receptive_field",
    "train_cyclegan",
    "train_pix2pix",
]

Array = npt.NDArray[np.float64]


def _l1(a: nn.Tensor, b: nn.Tensor) -> nn.Tensor:
    d = a - b
    return nn.mean(nn.relu(d) + nn.relu(-d))


class UNet(nn.Module):
    """A one-level U-Net: encode, downsample, upsample, concatenate the skip, decode.

    ``h1 = relu(conv(x))``, ``h2 = relu(conv_stride2(h1))``,
    ``h3 = relu(conv(upsample(h2)))`` and ``y = conv([h3, h1])``; the skip ``h1``
    carries the input's fine detail past the bottleneck (Isola et al. 2017, sec. 3.2.1,
    with one level instead of eight). The output is linear: a sigmoid (or the paper's
    tanh) saturates within a few dozen CycleGAN steps, when the adversarial term pushes
    every pixel to the target domain's background, and its gradient vanishes.

    Parameters
    ----------
    in_channels, out_channels : int
        Image channels on each side.
    width : int
        Feature maps per layer.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> UNet(1, 3, width=4, rng=0)(nn.Tensor(np.zeros((2, 1, 8, 8)))).shape
    (2, 3, 8, 8)
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 8,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        gen = np.random.default_rng(rng)
        self.enc = nn.Conv2d(in_channels, width, 3, padding=1, rng=gen)
        self.down = nn.Conv2d(width, width, 3, stride=2, padding=1, rng=gen)
        self.up = nn.Conv2d(width, width, 3, padding=1, rng=gen)
        self.dec = nn.Conv2d(2 * width, out_channels, 3, padding=1, rng=gen)

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Translate a batch of images.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, in_channels, H, W)`` images, with ``H`` and ``W`` even.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, out_channels, H, W)`` images; the output is linear (unbounded).
        """
        h1 = nn.relu(self.enc(x))
        h2 = nn.relu(self.down(h1))
        h3 = nn.relu(self.up(nn.upsample(h2, 2)))
        out: nn.Tensor = self.dec(nn.concat([h3, h1], axis=1))
        return out


def receptive_field(strides: Sequence[int], kernel: int = 3) -> int:
    """Side of the input patch that one output of a stack of ``kernel x kernel`` convolutions sees.

    ``r = 1 + sum_l (k - 1) prod_{j < l} s_j``.

    Parameters
    ----------
    strides : sequence of int
        Stride of each convolution, from input to output.
    kernel : int
        Kernel side ``k``, the same in every layer.

    Returns
    -------
    int
        The side in input pixels.

    Examples
    --------
    >>> receptive_field([2, 1]), receptive_field([2, 2, 2])
    (7, 15)
    """
    r, jump = 1, 1
    for s in strides:
        r += (kernel - 1) * jump
        jump *= s
    return r


class PatchDiscriminator(nn.Module):
    """A PatchGAN: 3x3 convolutions ending in a map of per-patch logits (Isola et al. 2017).

    Parameters
    ----------
    channels : int
        Input channels (the condition and the image stacked, for pix2pix).
    width : int
        Feature maps per hidden layer.
    strides : sequence of int
        Strides of the hidden convolutions; a final stride-1 convolution maps to one
        logit per position. The patch size is ``receptive_field([*strides, 1])``.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> D = PatchDiscriminator(2, width=4, strides=(2,), rng=0)
    >>> D.patch_size, D.logit_map(nn.Tensor(np.zeros((1, 2, 8, 8)))).shape
    (7, (1, 4, 4))
    """

    def __init__(
        self,
        channels: int,
        width: int = 8,
        strides: Sequence[int] = (2,),
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        gen = np.random.default_rng(rng)
        ins = [channels] + [width] * max(len(strides) - 1, 0)
        self.convs = [
            nn.Conv2d(c, width, 3, stride=s, padding=1, rng=gen)
            for c, s in zip(ins[: len(strides)], strides, strict=True)
        ]
        self.out = nn.Conv2d(width if strides else channels, 1, 3, padding=1, rng=gen)
        self.patch_size = receptive_field([*strides, 1])

    def logit_map(self, x: nn.Tensor) -> nn.Tensor:
        """Score every patch, keeping the spatial layout.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, channels, H, W)`` images.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, H', W')`` logits, positive for real. Each stride divides the sides, rounding up.
        """
        h = x
        for conv in self.convs:
            h = leaky_relu(conv(h))
        logits: nn.Tensor = self.out(h)
        return logits.reshape(x.shape[0], *logits.shape[2:])

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Every patch logit as one flat vector, for the GAN losses.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, channels, H, W)`` images.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B H' W',)``, the entries of :meth:`logit_map`.
        """
        return self.logit_map(x).reshape(-1)


def _images(x: npt.ArrayLike, name: str) -> Array:
    arr = np.asarray(x, dtype=np.float64)
    _validation.array(arr, name, ndim=4)
    return arr


def train_pix2pix(
    inputs: npt.ArrayLike,
    targets: npt.ArrayLike,
    *,
    steps: int,
    batch: int = 32,
    l1_weight: float = 100.0,
    gan: bool = True,
    width: int = 8,
    lr: float = 2e-3,
    eval_size: int = 16,
    seed: int = DEFAULT_SEED,
) -> TranslationResult:
    """Train a :class:`UNet` on aligned pairs with L1 and a PatchGAN (Isola et al. 2017).

    Parameters
    ----------
    inputs, targets : array_like
        Aligned images ``(n, C_in, H, W)`` and ``(n, C_out, H, W)`` in ``[0, 1]``.
    steps : int
        Generator steps (one discriminator step each).
    batch : int
        Pairs per step.
    l1_weight : float
        ``lambda`` of the L1 term; Isola et al. use 100.
    gan : bool
        Include the conditional adversarial term (``False`` is L1 regression only).
    width : int
        Feature maps of both networks.
    lr : float
        Adam step size, betas ``(0.5, 0.999)``.
    eval_size : int
        Translate the first ``eval_size`` inputs at the end.
    seed : int
        Initialization and batches.

    Returns
    -------
    TranslationResult

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).random((8, 1, 8, 8))
    >>> r = train_pix2pix(x, 1 - x, steps=3, batch=4, eval_size=2)
    >>> r.l1.shape, r.outputs.shape
    ((3,), (2, 1, 8, 8))
    """
    x_all, y_all = _images(inputs, "inputs"), _images(targets, "targets")
    if x_all.shape[0] != y_all.shape[0] or x_all.shape[2:] != y_all.shape[2:]:
        raise ValueError("inputs and targets must be aligned pairs of the same size")
    for name, value in (("steps", steps), ("batch", batch), ("eval_size", eval_size)):
        _validation.integer(value, name, minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    c_in, c_out = x_all.shape[1], y_all.shape[1]
    G = UNet(c_in, c_out, width, rng=rng)
    D = PatchDiscriminator(c_in + c_out, width, rng=rng)
    opt_g = nn.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = nn.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    l1s, d_losses, g_losses = np.zeros(steps), np.zeros(steps), np.zeros(steps)
    for step in range(steps):
        idx = rng.integers(x_all.shape[0], size=batch)
        x, y = nn.Tensor(x_all[idx]), nn.Tensor(y_all[idx])
        fake = G(x)
        if gan:
            d_loss = discriminator_loss(
                D(nn.concat([x, y], axis=1)), D(nn.concat([x, nn.Tensor(fake.data)], axis=1))
            )
            D.zero_grad()
            d_loss.backward()
            opt_d.step()
            d_losses[step] = d_loss.item()
        l1 = _l1(fake, y)
        loss = l1_weight * l1
        if gan:
            adv_loss = generator_loss(D(nn.concat([x, fake], axis=1)))
            loss = loss + adv_loss
            g_losses[step] = adv_loss.item()
        G.zero_grad()
        loss.backward()
        opt_g.step()
        l1s[step] = l1.item()
    with nn.no_grad():
        outputs = G(nn.Tensor(x_all[:eval_size])).data
    return TranslationResult(l1=l1s, d_losses=d_losses, g_losses=g_losses, outputs=outputs)


def train_cyclegan(
    x_domain: npt.ArrayLike,
    y_domain: npt.ArrayLike,
    *,
    steps: int,
    batch: int = 32,
    cycle_weight: float = 10.0,
    width: int = 8,
    lr: float = 2e-3,
    eval_size: int = 16,
    seed: int = DEFAULT_SEED,
) -> CycleResult:
    """Train ``G: X -> Y`` and ``F: Y -> X`` on unpaired images (Zhu et al. 2017).

    Parameters
    ----------
    x_domain, y_domain : array_like
        Unpaired images ``(n_x, C_x, H, W)`` and ``(n_y, C_y, H, W)`` in ``[0, 1]``;
        batches are drawn independently from each.
    steps : int
        Updates of both generators (and both discriminators).
    batch : int
        Images per domain per step.
    cycle_weight : float
        ``lambda`` of the cycle-consistency term; Zhu et al. use 10.
    width : int
        Feature maps of all four networks.
    lr : float
        Adam step size, betas ``(0.5, 0.999)``.
    eval_size : int
        Translate the first ``eval_size`` images of ``X`` at the end.
    seed : int
        Initialization and batches.

    Returns
    -------
    CycleResult

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).random((8, 1, 8, 8))
    >>> r = train_cyclegan(x, 1 - x, steps=2, batch=4, eval_size=3)
    >>> r.cycle.shape, r.translated.shape, r.reconstructed.shape
    ((2,), (3, 1, 8, 8), (3, 1, 8, 8))
    """
    xs, ys = _images(x_domain, "x_domain"), _images(y_domain, "y_domain")
    if xs.shape[2:] != ys.shape[2:]:
        raise ValueError("both domains must have the same image size")
    for name, value in (("steps", steps), ("batch", batch), ("eval_size", eval_size)):
        _validation.integer(value, name, minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    cx, cy = xs.shape[1], ys.shape[1]
    G, F = UNet(cx, cy, width, rng=rng), UNet(cy, cx, width, rng=rng)
    D_y, D_x = PatchDiscriminator(cy, width, rng=rng), PatchDiscriminator(cx, width, rng=rng)
    betas = (0.5, 0.999)
    opt_g = nn.Adam(G.parameters() + F.parameters(), lr=lr, betas=betas)
    opt_d = nn.Adam(D_x.parameters() + D_y.parameters(), lr=lr, betas=betas)
    cycles, g_losses = np.zeros(steps), np.zeros(steps)
    for step in range(steps):
        x = nn.Tensor(xs[rng.integers(xs.shape[0], size=batch)])
        y = nn.Tensor(ys[rng.integers(ys.shape[0], size=batch)])
        fake_y, fake_x = G(x), F(y)
        cycle = _l1(F(fake_y), x) + _l1(G(fake_x), y)
        adv_loss = generator_loss(D_y(fake_y)) + generator_loss(D_x(fake_x))
        G.zero_grad()
        F.zero_grad()
        (adv_loss + cycle_weight * cycle).backward()
        opt_g.step()
        d_loss = discriminator_loss(D_y(y), D_y(nn.Tensor(fake_y.data))) + discriminator_loss(
            D_x(x), D_x(nn.Tensor(fake_x.data))
        )
        D_x.zero_grad()
        D_y.zero_grad()
        d_loss.backward()
        opt_d.step()
        cycles[step], g_losses[step] = cycle.item(), adv_loss.item()
    with nn.no_grad():
        translated = G(nn.Tensor(xs[:eval_size]))
        reconstructed = F(translated).data
    return CycleResult(
        cycle=cycles, g_losses=g_losses, translated=translated.data, reconstructed=reconstructed
    )
