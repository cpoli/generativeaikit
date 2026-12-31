"""Perceiver (Jaegle et al., 2021): a small set of latent vectors reads any input, as a plain
array of elements, through cross-attention. The same network takes pixels, sound or both.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import FloatArray, IntArray
from generativeaikit.multimodal.systems.bridges import CrossAttention

__all__ = [
    "Perceiver",
    "attention_pairs",
    "audio_elements",
    "image_elements",
    "perceiver_accuracy",
    "train_perceiver",
]

_CONTENT, _POSITION = 24, 8


def _fourier(pos: FloatArray, bands: int) -> FloatArray:
    angle = np.pi * pos[:, None] * 2.0 ** np.arange(bands)
    return np.asarray(np.concatenate([np.sin(angle), np.cos(angle)], axis=1), dtype=np.float64)


def _elements(content: FloatArray, position: FloatArray, modality: int) -> FloatArray:
    n, m, c = content.shape
    out = np.zeros((n, m, _CONTENT + _POSITION + 2))
    out[:, :, :c] = content
    out[:, :, _CONTENT : _CONTENT + _POSITION] = position
    out[:, :, _CONTENT + _POSITION + modality] = 1.0
    return out


def image_elements(images: FloatArray) -> FloatArray:
    """Turn images into an array of elements, one per pixel.

    Each element holds the colour, Fourier features of the row and column, and a flag for
    the modality, padded to the 34 channels shared with :func:`audio_elements`.

    Parameters
    ----------
    images : numpy.ndarray
        ``(n, H, W, 3)`` images.

    Returns
    -------
    numpy.ndarray
        ``(n, H W, 34)`` elements.

    Examples
    --------
    >>> image_elements(np.zeros((2, 8, 8, 3))).shape
    (2, 64, 34)
    """
    x = _validation.array(images, "images", ndim=4)
    n, h, w, c = x.shape
    rows, cols = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    position = np.concatenate([_fourier(rows.ravel(), 2), _fourier(cols.ravel(), 2)], axis=1)
    return _elements(x.reshape(n, h * w, c), position, 0)


def audio_elements(waves: FloatArray) -> FloatArray:
    """Turn sounds into an array of elements, one per frame of 80 samples.

    Each element holds the log-magnitudes of 24 frequencies, Fourier features of the time,
    and a flag for the modality.

    Parameters
    ----------
    waves : numpy.ndarray
        ``(n, S)`` waveforms; samples after the last full frame are dropped.

    Returns
    -------
    numpy.ndarray
        ``(n, S // 80, 34)`` elements.

    Examples
    --------
    >>> audio_elements(np.zeros((2, 800))).shape
    (2, 10, 34)
    """
    x = _validation.array(waves, "waves", ndim=2)
    m = x.shape[1] // 80
    if m == 0:
        raise ValueError("waves must have at least 80 samples")
    frames = x[:, : 80 * m].reshape(len(x), m, 80) * np.hanning(80)
    content = np.log1p(np.abs(np.fft.rfft(frames, axis=-1)))[:, :, 1 : _CONTENT + 1]
    return _elements(content, _fourier(np.linspace(-1, 1, m), _POSITION // 2), 1)


def attention_pairs(n_inputs: int, n_latents: int | None = None, layers: int = 4) -> int:
    """Query-key pairs scored in one forward pass.

    Parameters
    ----------
    n_inputs : int
        Elements in the input, ``M``.
    n_latents : int, optional
        Latents ``N`` of a Perceiver, which scores ``layers * (M N + N^2)`` pairs. By
        default the count is for a Transformer over the inputs: ``layers * M^2``.
    layers : int, default 4
        Layers of the Transformer, or rounds of the Perceiver.

    Returns
    -------
    int
        The number of pairs.

    Examples
    --------
    >>> attention_pairs(50176), attention_pairs(50176, n_latents=512)
    (10070523904, 103809024)
    """
    _validation.integer(n_inputs, "n_inputs", 1)
    _validation.integer(layers, "layers", 1)
    if n_latents is None:
        return layers * n_inputs**2
    _validation.integer(n_latents, "n_latents", 1)
    return layers * (n_inputs * n_latents + n_latents**2)


class Perceiver(nn.Module):
    """Latents that alternately read the input and think among themselves.

    Every round applies the same weights: cross-attention from the latents to the input,
    then a Transformer block over the latents. The mean latent is classified.

    Parameters
    ----------
    n_classes : int
        Number of output classes.
    n_latents : int, default 8
        Number of latent vectors ``N``.
    dim : int, default 32
        Width of the latents, a multiple of 4.
    rounds : int, default 2
        Times the input is read.
    in_dim : int, default 34
        Channels of an input element.
    seed : int, default 0
        Seed of the initial weights.

    References
    ----------
    Jaegle, A., Gimeno, F., Brock, A., Zisserman, A., Vinyals, O. and Carreira, J. (2021).
    Perceiver: general perception with iterative attention. ICML. arXiv:2103.03206.

    Examples
    --------
    >>> Perceiver(4)(image_elements(np.zeros((2, 8, 8, 3)))).shape
    (2, 4)
    """

    def __init__(
        self,
        n_classes: int,
        n_latents: int = 8,
        dim: int = 32,
        rounds: int = 2,
        in_dim: int = _CONTENT + _POSITION + 2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _validation.integer(n_classes, "n_classes", 2)
        _validation.integer(n_latents, "n_latents", 1)
        _validation.integer(rounds, "rounds", 1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.rounds = rounds
        self.latents = nn.Tensor(rng.normal(0, 0.5, (n_latents, dim)), requires_grad=True)
        self.embed = nn.Linear(in_dim, dim, rng=rng)
        self.norm = nn.LayerNorm(dim)
        self.read = CrossAttention(dim, dim, rng)
        self.think = nn.TransformerBlock(dim, 4, rng, causal=False)
        self.head = nn.Linear(dim, n_classes, rng=rng)

    def forward(self, elements: FloatArray) -> nn.Tensor:
        """Classify each input array.

        Parameters
        ----------
        elements : numpy.ndarray
            ``(B, M, in_dim)`` input, of any length ``M`` and in any order.

        Returns
        -------
        Tensor
            ``(B, n_classes)`` logits. The attention of the last reading, ``(B, N, M)``, is
            kept in ``read.weights``.
        """
        memory = self.norm(self.embed(nn.Tensor(elements)))
        x = self.latents + nn.Tensor(np.zeros((len(elements), *self.latents.shape)))
        for _ in range(self.rounds):
            x = x + self.read(x, memory)
            x = self.think(x, None, None)
        out: nn.Tensor = self.head(x.mean(axis=1))
        return out


def train_perceiver(
    model: Perceiver,
    elements: FloatArray,
    labels: IntArray,
    steps: int = 400,
    batch: int = 64,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Train the classifier with cross-entropy and Adam.

    Parameters
    ----------
    model : Perceiver
        Trained in place.
    elements : numpy.ndarray
        ``(n, M, in_dim)`` inputs.
    labels : numpy.ndarray
        ``(n,)`` classes.
    steps : int, default 400
        Adam steps.
    batch : int, default 64
        Inputs per step, drawn with replacement.
    lr : float, default 0.003
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.
    """

    def loss_fn(m: nn.Module, b: IntArray) -> nn.Tensor:
        return nn.cross_entropy(m(elements[b]), labels[b])

    opt = nn.Adam(model.parameters(), lr=lr)
    n = len(labels)
    return nn.train(
        model,
        lambda r: r.integers(0, n, batch),
        loss_fn,
        opt,
        steps,
        seed,
        log_every=steps,
        clip=1.0,
    )


def perceiver_accuracy(model: Perceiver, elements: FloatArray, labels: IntArray) -> float:
    """Fraction of the inputs classified correctly.

    Parameters
    ----------
    model : Perceiver
        The model.
    elements : numpy.ndarray
        ``(n, M, in_dim)`` inputs.
    labels : numpy.ndarray
        ``(n,)`` true classes.

    Returns
    -------
    float
        The accuracy.
    """
    with nn.no_grad():
        return float(np.mean(np.argmax(model(elements).data, axis=1) == labels))
