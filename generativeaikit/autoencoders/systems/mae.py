"""Masked autoencoders (He et al. 2021): hide most image patches, reconstruct them.

An image is cut into patches; a random 75% are removed. The encoder, a bidirectional
transformer, sees only the visible patches with their position codes. A light decoder
receives the encoded patches plus a shared learned mask token at every hidden position,
and predicts the pixels of the hidden patches. The loss is the squared error on the
hidden patches only:

.. math::

    L = \\frac{1}{|M|} \\sum_{i \\in M} \\lVert \\hat x_i - x_i \\rVert^2 .

Because the encoder skips the masked patches, it costs a quarter of a full pass, and the
high mask ratio makes the task hard enough that the encoder must model the image rather
than interpolate neighbouring pixels.

References
----------
He, K., Chen, X., Xie, S., Li, Y., Dollár, P. and Girshick, R. (2022). Masked autoencoders
are scalable vision learners. *CVPR*. arXiv:2111.06377
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, IntArray, MAETraining

__all__ = ["MAE", "patchify", "random_masking", "train_mae", "unpatchify"]


def patchify(images: FloatArray, patch: int) -> FloatArray:
    """Cut ``(n, H, W)`` images into ``(n, (H/p)(W/p), p*p)`` patches, row-major.

    Parameters
    ----------
    images : numpy.ndarray
        ``(n, H, W)`` images.
    patch : int
        The patch side ``p`` in pixels; it must divide ``H`` and ``W``.

    Returns
    -------
    numpy.ndarray
        ``(n, (H/p)(W/p), p*p)`` flattened patches.

    Examples
    --------
    >>> import numpy as np
    >>> patchify(np.arange(16.0).reshape(1, 4, 4), 2)[0, 1].tolist()
    [2.0, 3.0, 6.0, 7.0]
    """
    _validation.array(images, "images", ndim=3, kind="f")
    _validation.integer(patch, "patch", minimum=1)
    n, h, w = images.shape
    if h % patch or w % patch:
        raise ValueError(f"image size {h}x{w} is not divisible by patch {patch}")
    grid = images.reshape(n, h // patch, patch, w // patch, patch).transpose(0, 1, 3, 2, 4)
    out: FloatArray = grid.reshape(n, -1, patch * patch)
    return out


def unpatchify(patches: FloatArray, size: int) -> FloatArray:
    """The inverse of :func:`patchify` for square ``size x size`` images.

    Parameters
    ----------
    patches : numpy.ndarray
        ``(n, count, p*p)`` flattened patches in row-major order.
    size : int
        The side of the images in pixels.

    Returns
    -------
    numpy.ndarray
        ``(n, size, size)`` images.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).random((2, 4, 4))
    >>> bool(np.array_equal(unpatchify(patchify(x, 2), 4), x))
    True
    """
    _validation.array(patches, "patches", ndim=3, kind="f")
    n, count, area = patches.shape
    patch = int(round(np.sqrt(area)))
    side = size // patch
    if patch * patch != area or side * side != count or side * patch != size:
        raise ValueError(f"patches of shape {patches.shape} do not tile a {size}x{size} image")
    grid = patches.reshape(n, side, side, patch, patch).transpose(0, 1, 3, 2, 4)
    out: FloatArray = grid.reshape(n, size, size)
    return out


def random_masking(
    n: int, count: int, mask_ratio: float, rng: np.random.Generator
) -> tuple[IntArray, IntArray, np.ndarray]:
    """Per-row random patch masks, as in He et al.: shuffle, keep the first ones.

    Parameters
    ----------
    n : int
        The number of images.
    count : int
        The number of patches per image.
    mask_ratio : float
        The fraction of patches to hide, in ``[0, 1]``.
    rng : numpy.random.Generator
        The source of the shuffles; it is advanced.

    Returns
    -------
    keep : numpy.ndarray
        ``(n, n_keep)`` indices of the visible patches, ``n_keep = round(count (1 - ratio))``
        (at least 1).
    restore : numpy.ndarray
        ``(n, count)`` the inverse of the shuffle: if ``tokens`` lists the visible
        patches then the masked ones, ``tokens[i, restore[i]]`` is back in patch order.
    mask : numpy.ndarray
        ``(n, count)`` boolean, ``True`` where the patch is hidden.

    Examples
    --------
    >>> import numpy as np
    >>> keep, restore, mask = random_masking(2, 8, 0.75, np.random.default_rng(0))
    >>> keep.shape, mask.sum(axis=1).tolist()
    ((2, 2), [6, 6])
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(count, "count", minimum=1)
    _validation.probability(mask_ratio, "mask_ratio")
    n_keep = max(1, int(round(count * (1 - mask_ratio))))
    shuffle = np.argsort(rng.random((n, count)), axis=1)
    restore = np.argsort(shuffle, axis=1)
    mask = np.ones((n, count), dtype=bool)
    np.put_along_axis(mask, shuffle[:, :n_keep], False, axis=1)
    return shuffle[:, :n_keep], restore, mask


class MAE(nn.Module):
    """A tiny masked autoencoder for square grey images.

    Parameters
    ----------
    image_size : int
        The side of the square images in pixels.
    patch : int
        The side of the square patches in pixels; it must divide ``image_size``.
    d_model : int
        The width of the encoder.
    n_layers : int
        The number of encoder blocks.
    n_heads : int
        The attention heads of each encoder block; they must divide ``d_model``.
    decoder_dim : int
        The width of the decoder, usually narrower than the encoder.
    decoder_layers : int
        The number of decoder blocks, usually fewer than in the encoder.
    rng : int or numpy.random.Generator
        The seed of the initial weights.

    Notes
    -----
    Both transformers use :class:`~generativeaikit.neural.TransformerBlock` with its causal mask
    switched off, so every patch attends to every other. Positions are the fixed codes of
    :func:`~generativeaikit.neural.sinusoidal_positions`, as in the paper.

    Examples
    --------
    >>> import numpy as np
    >>> mae = MAE(8, 2, rng=0)
    >>> pred, mask = mae.predict(np.zeros((3, 8, 8)), 0.75, np.random.default_rng(0))
    >>> pred.shape, mask.shape, int(mask[0].sum())
    ((3, 16, 4), (3, 16), 12)
    """

    def __init__(
        self,
        image_size: int = 8,
        patch: int = 2,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 2,
        decoder_dim: int = 16,
        decoder_layers: int = 1,
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(image_size, "image_size", minimum=1)
        _validation.integer(patch, "patch", minimum=1)
        if image_size % patch:
            raise ValueError(f"image_size {image_size} is not divisible by patch {patch}")
        gen = np.random.default_rng(rng)
        self.image_size, self.patch = image_size, patch
        self.count = (image_size // patch) ** 2
        self.embed = nn.Linear(patch * patch, d_model, rng=gen)
        self.blocks = [
            nn.TransformerBlock(d_model, n_heads, rng=gen, causal=False) for _ in range(n_layers)
        ]
        self.norm = nn.LayerNorm(d_model)
        self.to_decoder = nn.Linear(d_model, decoder_dim, rng=gen)
        self.mask_token = nn.Tensor(gen.normal(0.0, 0.02, decoder_dim), requires_grad=True)
        self.decoder_blocks = [
            nn.TransformerBlock(decoder_dim, n_heads, rng=gen, causal=False)
            for _ in range(decoder_layers)
        ]
        self.head = nn.Linear(decoder_dim, patch * patch, rng=gen)
        self._enc_pos = nn.sinusoidal_positions(self.count, d_model)
        self._dec_pos = nn.sinusoidal_positions(self.count, decoder_dim)

    def encode(self, patches: FloatArray, keep: IntArray) -> nn.Tensor:
        """Encode the visible patches only.

        Parameters
        ----------
        patches : numpy.ndarray
            ``(n, count, p*p)`` all the patches, from :func:`patchify`.
        keep : numpy.ndarray
            ``(n, n_keep)`` indices of the visible patches, from
            :func:`random_masking`.

        Returns
        -------
        Tensor
            ``(n, n_keep, d_model)`` encodings, in the order of ``keep``.
        """
        rows = np.arange(len(patches))[:, None]
        x = self.embed(nn.Tensor(patches[rows, keep])) + self._enc_pos[keep]
        for block in self.blocks:
            x = block(x)
        out: nn.Tensor = self.norm(x)
        return out

    def decode(self, latent: nn.Tensor, restore: IntArray) -> nn.Tensor:
        """Predict the pixels of every patch from the encodings of the visible ones.

        Parameters
        ----------
        latent : Tensor
            ``(n, n_keep, d_model)`` encodings from :meth:`encode`.
        restore : numpy.ndarray
            ``(n, count)`` the inverse shuffle from :func:`random_masking`.

        Returns
        -------
        Tensor
            ``(n, count, p*p)`` pixel predictions, in patch order.
        """
        n, n_keep = latent.shape[0], latent.shape[1]
        visible = self.to_decoder(latent)
        hidden = nn.Tensor(np.ones((n, self.count - n_keep, 1))) * self.mask_token
        tokens = nn.concat([visible, hidden], axis=1)
        x = tokens[np.arange(n)[:, None], restore] + self._dec_pos
        for block in self.decoder_blocks:
            x = block(x)
        out: nn.Tensor = self.head(x)
        return out

    def predict(
        self, images: FloatArray, mask_ratio: float, rng: np.random.Generator
    ) -> tuple[nn.Tensor, np.ndarray]:
        """Mask a batch at random, then encode and decode it.

        Parameters
        ----------
        images : numpy.ndarray
            ``(n, image_size, image_size)`` images.
        mask_ratio : float
            The fraction of patches to hide, in ``[0, 1]``.
        rng : numpy.random.Generator
            The source of the masks; it is advanced.

        Returns
        -------
        prediction : Tensor
            ``(n, count, p*p)`` pixel predictions for every patch, visible ones
            included.
        mask : numpy.ndarray
            ``(n, count)`` boolean, ``True`` where the patch was hidden.
        """
        _validation.array(images, "images", shape=(None, self.image_size, self.image_size))
        patches = patchify(images, self.patch)
        keep, restore, mask = random_masking(len(images), self.count, mask_ratio, rng)
        return self.decode(self.encode(patches, keep), restore), mask

    def loss(self, images: FloatArray, mask_ratio: float, rng: np.random.Generator) -> nn.Tensor:
        """The reconstruction loss on the hidden patches of a randomly masked batch.

        Parameters
        ----------
        images : numpy.ndarray
            ``(n, image_size, image_size)`` images.
        mask_ratio : float
            The fraction of patches to hide; at least one patch must end up
            hidden.
        rng : numpy.random.Generator
            The source of the masks; it is advanced.

        Returns
        -------
        Tensor
            A scalar: the mean squared error per hidden pixel.
        """
        pred, mask = self.predict(images, mask_ratio, rng)
        target = patchify(images, self.patch)
        weight = mask[..., None] / (mask.sum() * self.patch * self.patch)
        out: nn.Tensor = ((pred - target) ** 2 * weight).sum()
        return out

    def reconstruct(
        self, images: FloatArray, mask_ratio: float = 0.75, seed: int = DEFAULT_SEED
    ) -> tuple[FloatArray, np.ndarray]:
        """Hide random patches and fill them in with the model's predictions.

        Parameters
        ----------
        images : numpy.ndarray
            ``(n, image_size, image_size)`` images.
        mask_ratio : float
            The fraction of patches to hide, in ``[0, 1]``.
        seed : int
            The seed of the masks.

        Returns
        -------
        filled : numpy.ndarray
            ``(n, image_size, image_size)`` images whose visible patches are
            unchanged.
        mask : numpy.ndarray
            ``(n, count)`` boolean, ``True`` where the patch was hidden.
        """
        _validation.seed(seed)
        with nn.no_grad():
            pred, mask = self.predict(images, mask_ratio, np.random.default_rng(seed))
        patches = np.where(mask[..., None], pred.data, patchify(images, self.patch))
        return unpatchify(patches, self.image_size), mask


def train_mae(
    model: MAE,
    images: FloatArray,
    steps: int,
    lr: float = 3e-3,
    batch_size: int = 32,
    mask_ratio: float = 0.75,
    seed: int = DEFAULT_SEED,
) -> MAETraining:
    """Train an :class:`MAE` with Adam on fresh random masks every step.

    Parameters
    ----------
    model : MAE
        Updated in place.
    images : numpy.ndarray
        ``(n, size, size)`` training images.
    steps : int
        Adam steps.
    lr : float
        The Adam learning rate.
    batch_size : int
        Minibatch size (sampled with replacement).
    mask_ratio : float
        The fraction of patches hidden; He et al. find 0.75 best.
    seed : int
        The seed of the minibatches and the masks.

    Returns
    -------
    MAETraining
        The loss at every step and the mask ratio.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).random((8, 8, 8))
    >>> train_mae(MAE(8, 2, rng=0), x, steps=2, batch_size=4).losses.shape
    (2,)
    """
    _validation.array(images, "images", ndim=3, kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.probability(mask_ratio, "mask_ratio")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    losses = np.empty(steps)
    for step in range(steps):
        batch = images[rng.integers(0, len(images), size=batch_size)]
        opt.zero_grad()
        loss = model.loss(batch, mask_ratio, rng)
        loss.backward()
        opt.step()
        losses[step] = loss.item()
    return MAETraining(losses=losses, mask_ratio=float(mask_ratio))
