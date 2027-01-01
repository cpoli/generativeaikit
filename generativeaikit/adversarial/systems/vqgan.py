"""Vector-quantized autoencoders with an adversarial loss (Esser, Rombach and Ommer 2021).

An encoder maps an image to a grid of vectors ``z_e``; each is replaced by its nearest
codebook entry ``e_k`` (van den Oord et al. 2017, "VQ-VAE"). The argmin has no
gradient, so the decoder's gradient is copied straight through to the encoder,
``z_q = z_e + \\mathrm{sg}[e_k - z_e]``. The codebook and encoder are pulled together by

.. math::

    L_{VQ} = \\| \\mathrm{sg}[z_e] - e_k \\|^2 + \\beta \\, \\| z_e - \\mathrm{sg}[e_k] \\|^2,

and VQGAN adds a patch discriminator to the reconstruction loss, so that the decoder
produces sharp local texture instead of the blur an L1 or L2 loss settles for.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import VQGANResult
from generativeaikit.adversarial.systems.losses import abs_, discriminator_loss, generator_loss
from generativeaikit.adversarial.systems.translation import PatchDiscriminator
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["VQAutoencoder", "nearest_codes", "train_vqgan", "vector_quantize"]

Array = npt.NDArray[np.float64]


def nearest_codes(z: npt.ArrayLike, codebook: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Index of the nearest codebook row (Euclidean) for each row of ``z``.

    Parameters
    ----------
    z : array_like
        ``(N, D)`` vectors.
    codebook : array_like
        ``(K, D)`` codes.

    Returns
    -------
    ndarray
        ``(N,)`` integer indices in ``range(K)``; ties go to the lowest.

    Examples
    --------
    >>> nearest_codes([[0.1, 0.0], [0.9, 1.2]], [[0.0, 0.0], [1.0, 1.0]]).tolist()
    [0, 1]
    """
    zz = np.asarray(z, dtype=np.float64)
    cb = np.asarray(codebook, dtype=np.float64)
    _validation.array(zz, "z", ndim=2)
    _validation.array(cb, "codebook", ndim=2, shape=(None, zz.shape[1]))
    d2 = (zz * zz).sum(1)[:, None] - 2 * zz @ cb.T + (cb * cb).sum(1)[None, :]
    out: npt.NDArray[np.int64] = np.argmin(d2, axis=1).astype(np.int64)
    return out


def vector_quantize(
    z: nn.Tensor, codebook: nn.Tensor, beta: float = 0.25
) -> tuple[nn.Tensor, nn.Tensor, npt.NDArray[np.int64]]:
    """Quantize rows to their nearest codes, with a straight-through gradient.

    Parameters
    ----------
    z : ~generativeaikit.neural.Tensor
        ``(N, D)`` encoder outputs.
    codebook : ~generativeaikit.neural.Tensor
        ``(K, D)`` codes.
    beta : float
        Weight of the commitment term, positive.

    Returns
    -------
    z_q : ~generativeaikit.neural.Tensor
        ``(N, D)`` chosen codes; the backward pass sends their gradient unchanged to ``z``.
    vq_loss : ~generativeaikit.neural.Tensor
        Scalar: the codebook term plus ``beta`` times the commitment term, each a mean over entries.
    indices : ndarray
        ``(N,)`` integer index of each chosen code.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> zq, loss, idx = vector_quantize(nn.Tensor([[0.2, 0.0]]), nn.Tensor([[0.0, 0.0]]))
    >>> zq.data.tolist(), round(loss.item(), 6), idx.tolist()
    ([[0.0, 0.0]], 0.025, [0])
    """
    _validation.positive(beta, "beta")
    idx = nearest_codes(z.data, codebook.data)
    e = codebook[idx]
    codebook_term = nn.mean((nn.Tensor(z.data) - e) ** 2)
    commitment = nn.mean((z - nn.Tensor(e.data)) ** 2)
    z_q = z + nn.Tensor(e.data - z.data)
    return z_q, codebook_term + commitment * beta, idx


class VQAutoencoder(nn.Module):
    """A conv encoder to a ``(dim, H/2, W/2)`` grid, a codebook, and a conv decoder.

    Parameters
    ----------
    channels : int
        Image channels.
    codes : int
        Codebook size ``K``.
    dim : int
        Code dimension ``D``.
    width : int
        Hidden feature maps.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> ae = VQAutoencoder(codes=4, dim=2, width=4, rng=0)
    >>> out, loss, idx = ae(nn.Tensor(np.zeros((2, 1, 8, 8))))
    >>> out.shape, idx.shape
    ((2, 1, 8, 8), (2, 4, 4))
    """

    def __init__(
        self,
        channels: int = 1,
        codes: int = 16,
        dim: int = 4,
        width: int = 8,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        gen = np.random.default_rng(rng)
        self.dim = dim
        self.enc1 = nn.Conv2d(channels, width, 3, padding=1, rng=gen)
        self.enc2 = nn.Conv2d(width, dim, 3, stride=2, padding=1, rng=gen)
        self.codebook = nn.Tensor(gen.uniform(-1 / codes, 1 / codes, size=(codes, dim)), True)
        self.dec1 = nn.Conv2d(dim, width, 3, padding=1, rng=gen)
        self.dec2 = nn.Conv2d(width, channels, 3, padding=1, rng=gen)

    def encode(self, x: nn.Tensor) -> nn.Tensor:
        """Encode images to continuous latents.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, channels, H, W)`` images, with ``H`` and ``W`` even.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, dim, H/2, W/2)`` latents, not yet quantized.
        """
        out: nn.Tensor = self.enc2(nn.relu(self.enc1(x)))
        return out

    def decode(self, z_q: nn.Tensor) -> nn.Tensor:
        """Decode quantized latents to images.

        Parameters
        ----------
        z_q : ~generativeaikit.neural.Tensor
            ``(B, dim, H/2, W/2)`` quantized latents.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, channels, H, W)`` images; the output is linear (unbounded).
        """
        out: nn.Tensor = self.dec2(nn.relu(self.dec1(nn.upsample(z_q, 2))))
        return out

    def forward(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor, npt.NDArray[np.int64]]:
        """Encode, quantize and decode a batch of images.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, channels, H, W)`` images, with ``H`` and ``W`` even.

        Returns
        -------
        reconstruction : ~generativeaikit.neural.Tensor
            ``(B, channels, H, W)`` decoded images.
        vq_loss : ~generativeaikit.neural.Tensor
            Scalar loss of :func:`vector_quantize`, with its default ``beta``.
        indices : ndarray
            ``(B, H/2, W/2)`` integer code indices.
        """
        z = self.encode(x)
        b, d, h, w = z.shape
        rows = z.transpose(0, 2, 3, 1).reshape(b * h * w, d)
        z_q, vq_loss, idx = vector_quantize(rows, self.codebook)
        grid = z_q.reshape(b, h, w, d).transpose(0, 3, 1, 2)
        return self.decode(grid), vq_loss, idx.reshape(b, h, w)


def train_vqgan(
    images: npt.ArrayLike,
    *,
    steps: int,
    codes: int = 16,
    dim: int = 4,
    adversarial_weight: float = 0.0,
    batch: int = 32,
    width: int = 8,
    lr: float = 2e-3,
    eval_size: int = 16,
    seed: int = DEFAULT_SEED,
) -> VQGANResult:
    """Train a :class:`VQAutoencoder` with L1 + VQ loss, plus an optional patch GAN term.

    With ``adversarial_weight > 0`` a :class:`PatchDiscriminator` is trained alongside
    and the autoencoder also minimizes the non-saturating generator loss, as in VQGAN
    (which weights it adaptively; here the weight is fixed).

    Parameters
    ----------
    images : array_like
        ``(n, C, H, W)`` images with even ``H`` and ``W``.
    steps : int
        Training steps.
    codes, dim : int
        Codebook size and code dimension.
    adversarial_weight : float
        Weight of the generator loss; 0 is a plain VQ-VAE with an L1 loss.
    batch : int
        Batch size.
    width : int
        Hidden feature maps of both networks.
    lr : float
        Adam step size.
    eval_size : int
        Number of training images reconstructed at the end.
    seed : int
        Initialization and batches.

    Returns
    -------
    VQGANResult

    Examples
    --------
    >>> import numpy as np
    >>> r = train_vqgan(np.zeros((8, 1, 4, 4)), steps=2, codes=4, batch=4, eval_size=2)
    >>> r.reconstruction.shape, int(r.codebook_usage.sum())
    ((2,), 8)
    """
    x_all = np.asarray(images, dtype=np.float64)
    _validation.array(x_all, "images", ndim=4)
    for name, value in (("steps", steps), ("batch", batch), ("eval_size", eval_size)):
        _validation.integer(value, name, minimum=1)
    if adversarial_weight < 0:
        raise ValueError("adversarial_weight must be non-negative")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    model = VQAutoencoder(x_all.shape[1], codes, dim, width, rng=rng)
    opt = nn.Adam(model.parameters(), lr=lr, betas=(0.5, 0.9))
    disc = PatchDiscriminator(x_all.shape[1], width, rng=rng) if adversarial_weight else None
    opt_d = nn.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.9)) if disc else None
    recon = np.zeros(steps)
    for step in range(steps):
        x = nn.Tensor(x_all[rng.integers(x_all.shape[0], size=batch)])
        out, vq_loss, _ = model(x)
        l1 = nn.mean(abs_(out - x))
        loss = l1 + vq_loss
        if disc is not None and opt_d is not None:
            d_loss = discriminator_loss(disc(x), disc(nn.Tensor(out.data)))
            disc.zero_grad()
            d_loss.backward()
            opt_d.step()
            loss = loss + generator_loss(disc(out)) * adversarial_weight
        model.zero_grad()
        loss.backward()
        opt.step()
        recon[step] = l1.item()
    with nn.no_grad():
        outputs, _, idx = model(nn.Tensor(x_all[:eval_size]))
    usage = np.bincount(idx.ravel(), minlength=codes).astype(np.int64)
    return VQGANResult(reconstruction=recon, codebook_usage=usage, outputs=outputs.data)
