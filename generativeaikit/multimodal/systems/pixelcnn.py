"""PixelCNN: images one pixel at a time through masked convolutions (van den Oord et al.,
2016), on binary shape silhouettes, optionally conditioned on the caption."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import FloatArray, ImageText, IntArray

__all__ = [
    "PixelCNN",
    "binarize",
    "independent_bits",
    "mask_offsets",
    "train_pixelcnn",
]


def binarize(data: ImageText) -> IntArray:
    """``(n, H, W)`` silhouettes: 1 where any colour channel is lit.

    Parameters
    ----------
    data : ImageText
        The images.

    Returns
    -------
    numpy.ndarray
        ``(n, H, W)`` array of 0 and 1, where 1 marks a pixel whose brightest channel is
        above 0.5.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> binarize(image_text(2, seed=0)).shape
    (2, 8, 8)
    """
    return np.asarray(data.images.max(axis=-1) > 0.5, dtype=np.int64)


def mask_offsets(kind: str, radius: int = 1) -> tuple[tuple[int, int], ...]:
    """Offsets that a masked ``(2r+1) x (2r+1)`` kernel may read.

    Parameters
    ----------
    kind : {'A', 'B'}
        Mask type.
    radius : int, default 1
        Kernel radius ``r``.

    Returns
    -------
    tuple of tuple of int
        The ``(dy, dx)`` offsets from the centre, rows first.

    Raises
    ------
    ValueError
        Unknown ``kind``.

    Examples
    --------
    >>> mask_offsets("A")
    ((-1, -1), (-1, 0), (-1, 1), (0, -1))
    >>> len(mask_offsets("B", 2))
    13
    """
    if kind not in ("A", "B"):
        raise ValueError(f"kind must be 'A' or 'B', not {kind!r}")
    r = radius
    out = [(dy, dx) for dy in range(-r, 1) for dx in range(-r, r + 1) if dy < 0 or dx < 0]
    if kind == "B":
        out.append((0, 0))
    return tuple(out)


def _look(x: nn.Tensor, dy: int, dx: int, r: int) -> nn.Tensor:
    """``y[:, i, j] = x[:, i + dy, j + dx]``, zero outside the image; ``|dy|, |dx| <= r``."""
    B, H, W, C = x.shape
    rows = nn.Tensor(np.zeros((B, r, W, C)))
    p = nn.concat([rows, x, rows], axis=1)
    cols = nn.Tensor(np.zeros((B, H + 2 * r, r, C)))
    p = nn.concat([cols, p, cols], axis=2)
    return nn.getitem(p, (slice(None), slice(r + dy, r + dy + H), slice(r + dx, r + dx + W)))


class _MaskedConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, kind: str, rng: np.random.Generator) -> None:
        super().__init__()
        self.offsets = mask_offsets(kind)
        self.taps = [nn.Linear(c_in, c_out, bias=i == 0, rng=rng) for i in range(len(self.offsets))]

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        out: nn.Tensor | None = None
        for (dy, dx), tap in zip(self.offsets, self.taps, strict=True):
            y: nn.Tensor = tap(_look(x, dy, dx, 1))
            out = y if out is None else out + y
        assert out is not None
        return out


class PixelCNN(nn.Module):
    """A type-A masked convolution, residual type-B layers and a per-pixel Bernoulli head.

    :math:`p(x) = \\prod_i p(x_i \\mid x_{<i}, h)` in raster order, with an optional
    conditioning vector :math:`h` (the caption's attribute one-hots) added to every layer,
    as in conditional PixelCNN.

    Parameters
    ----------
    channels : int, default 16
        Hidden channels.
    n_layers : int, default 3
        Type-B layers after the first.
    cond_dim : int, default 0
        Width of the conditioning vector; 0 for none.
    seed : int, default 0
        Seed of the initial weights.

    References
    ----------
    van den Oord, A., Kalchbrenner, N. et al. (2016). Conditional image generation with
    PixelCNN decoders. NeurIPS 2016.

    Examples
    --------
    >>> import numpy as np
    >>> PixelCNN(channels=4)(np.zeros((2, 8, 8), dtype=np.int64)).shape
    (2, 8, 8, 2)
    """

    def __init__(
        self, channels: int = 16, n_layers: int = 3, cond_dim: int = 0, seed: int = 0
    ) -> None:
        super().__init__()
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.first = _MaskedConv(1, channels, "A", rng)
        self.layers = [_MaskedConv(channels, channels, "B", rng) for _ in range(n_layers)]
        self.cond_dim = cond_dim
        self.cond = (
            [nn.Linear(cond_dim, channels, bias=False, rng=rng) for _ in range(n_layers + 1)]
            if cond_dim
            else []
        )
        self.head = nn.Linear(channels, 2, rng=rng)

    def forward(self, x: IntArray, h: FloatArray | None = None) -> nn.Tensor:
        """Logits of each pixel given the earlier ones.

        Parameters
        ----------
        x : numpy.ndarray
            ``(B, H, W)`` binary images.
        h : numpy.ndarray, optional
            ``(B, cond_dim)`` conditioning vectors; needed when ``cond_dim`` is not 0.

        Returns
        -------
        Tensor
            ``(B, H, W, 2)`` logits of the values 0 and 1.

        Raises
        ------
        ValueError
            The model is conditioned and ``h`` is missing.
        """
        if self.cond_dim and h is None:
            raise ValueError("this PixelCNN is conditioned: pass h")
        B = np.asarray(x).shape[0]
        ht = None if h is None else nn.Tensor(np.asarray(h, dtype=np.float64).reshape(B, 1, 1, -1))
        z = self.first(nn.Tensor(np.asarray(x, dtype=np.float64)[..., None]))
        if ht is not None:
            z = z + self.cond[0](ht)
        z = nn.relu(z)
        for i, layer in enumerate(self.layers):
            a = layer(z)
            if ht is not None:
                a = a + self.cond[i + 1](ht)
            z = z + nn.relu(a)
        out: nn.Tensor = self.head(z)
        return out

    def loss(self, x: IntArray, h: FloatArray | None = None) -> nn.Tensor:
        """Mean negative log-likelihood per pixel, in nats.

        Parameters
        ----------
        x : numpy.ndarray
            ``(B, H, W)`` binary images.
        h : numpy.ndarray, optional
            ``(B, cond_dim)`` conditioning vectors.

        Returns
        -------
        Tensor
            The scalar loss.
        """
        return nn.cross_entropy(self(x, h), np.asarray(x, dtype=np.int64))

    def bits_per_pixel(self, x: IntArray, h: FloatArray | None = None) -> float:
        """Mean negative log-likelihood per pixel, in bits.

        Parameters
        ----------
        x : numpy.ndarray
            ``(B, H, W)`` binary images.
        h : numpy.ndarray, optional
            ``(B, cond_dim)`` conditioning vectors.

        Returns
        -------
        float
            Bits per pixel; a fair coin per pixel costs 1.
        """
        with nn.no_grad():
            return float(self.loss(x, h).item() / np.log(2))

    def sample(self, n: int, size: int = 8, h: FloatArray | None = None, seed: int = 0) -> IntArray:
        """Draw images pixel by pixel, in raster order.

        Parameters
        ----------
        n : int
            Number of images.
        size : int, default 8
            Image side.
        h : numpy.ndarray, optional
            ``(n, cond_dim)`` conditioning vectors, one per image.
        seed : int, default 0
            Seed of the draws.

        Returns
        -------
        numpy.ndarray
            ``(n, size, size)`` binary images.
        """
        _validation.integer(n, "n", 1)
        rng = np.random.default_rng(seed)
        x = np.zeros((n, size, size), dtype=np.int64)
        with nn.no_grad():
            for i in range(size):
                for j in range(size):
                    logits = self(x, h).data[:, i, j]
                    p = np.exp(logits[:, 1] - np.logaddexp(logits[:, 0], logits[:, 1]))
                    x[:, i, j] = rng.random(n) < p
        return x


def independent_bits(train: IntArray, test: IntArray) -> float:
    """Bits per pixel of ``test`` under independent per-pixel Bernoullis fitted to ``train``.

    The baseline a PixelCNN must beat: it knows where pixels tend to be lit, but not that
    neighbouring pixels agree. Frequencies are Laplace-smoothed.

    Parameters
    ----------
    train : numpy.ndarray
        ``(n, H, W)`` binary images that give the frequencies.
    test : numpy.ndarray
        ``(m, H, W)`` binary images to score.

    Returns
    -------
    float
        Bits per pixel.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.zeros((4, 2, 2), dtype=np.int64)
    >>> bool(independent_bits(x, x) < 0.33)
    True
    """
    p = (train.sum(axis=0) + 1) / (len(train) + 2)
    ll = test * np.log2(p) + (1 - test) * np.log2(1 - p)
    return float(-ll.mean())


def train_pixelcnn(
    model: PixelCNN,
    x: IntArray,
    h: FloatArray | None = None,
    steps: int = 300,
    batch: int = 32,
    lr: float = 1e-2,
    seed: int = 0,
) -> nn.TrainResult:
    """Train on random mini-batches of binary images with Adam.

    Parameters
    ----------
    model : PixelCNN
        The model to train, in place.
    x : numpy.ndarray
        ``(n, H, W)`` binary images.
    h : numpy.ndarray, optional
        ``(n, cond_dim)`` conditioning vectors, one per image.
    steps : int, default 300
        Adam steps.
    batch : int, default 32
        Images per step, drawn with replacement.
    lr : float, default 0.01
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.
    """

    def sample(r: np.random.Generator) -> IntArray:
        return r.integers(0, len(x), batch)

    def loss_fn(m: nn.Module, rows: IntArray) -> nn.Tensor:
        return model.loss(x[rows], None if h is None else h[rows])

    opt = nn.Adam(model.parameters(), lr=lr)
    return nn.train(model, sample, loss_fn, opt, steps, seed, log_every=steps)
