"""Grad-CAM (Selvaraju et al. 2017): where a convolutional network looks for a class.

The last convolutional layer still has a spatial layout. Weighting its channels by the
average gradient of a class logit, summing and keeping the positive part gives a coarse map
of the evidence for that class. For a network that ends in global average pooling and one
linear layer, as here, it is the class activation map of Zhou et al. (2016) up to a factor.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, datasets
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray
from generativeaikit.interpretability.utils.models import class_logit

__all__ = ["ShapeCNN", "grad_cam", "shape_scenes", "train_shape_cnn"]


class ShapeCNN(nn.Module):
    """Two convolutions, global average pooling and a linear classifier.

    Pooling makes the network accept images of any size.

    Parameters
    ----------
    n_classes : int, default 4
        Number of classes.
    channels : int, default 24
        Channels of the last convolutional layer.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> ShapeCNN()(np.zeros((2, 8, 16, 3))).shape
    (2, 4)
    """

    def __init__(self, n_classes: int = 4, channels: int = 24, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(n_classes, "n_classes", minimum=2)
        _validation.integer(channels, "channels", minimum=1)
        rng = np.random.default_rng(seed)
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, rng=rng)
        self.conv2 = nn.Conv2d(16, channels, 3, padding=1, rng=rng)
        self.out = nn.Linear(channels, n_classes, rng=rng)

    def features(self, images: FloatArray) -> nn.Tensor:
        """Activations of the last convolutional layer.

        Parameters
        ----------
        images : numpy.ndarray
            ``(n, H, W, 3)`` pixels.

        Returns
        -------
        Tensor
            ``(n, channels, H, W)`` non-negative activations.
        """
        x = nn.Tensor(np.asarray(images, dtype=float).transpose(0, 3, 1, 2))
        return nn.relu(self.conv2(nn.relu(self.conv1(x))))

    def head(self, features: nn.Tensor) -> nn.Tensor:
        """Logits from the last convolutional layer.

        Parameters
        ----------
        features : Tensor
            ``(n, channels, H, W)`` activations.

        Returns
        -------
        Tensor
            ``(n, n_classes)`` logits.
        """
        out: nn.Tensor = self.out(features.mean(axis=(2, 3)))
        return out

    def forward(self, images: FloatArray) -> nn.Tensor:
        """Logits of a batch of images.

        Parameters
        ----------
        images : numpy.ndarray
            ``(n, H, W, 3)`` pixels.

        Returns
        -------
        Tensor
            ``(n, n_classes)`` logits.
        """
        return self.head(self.features(images))


def train_shape_cnn(n: int = 1200, steps: int = 300, lr: float = 1e-2, seed: int = 0) -> ShapeCNN:
    """Train a :class:`ShapeCNN` to name the one shape in an ``8 x 8`` image.

    Parameters
    ----------
    n : int, default 1200
        Number of training images.
    steps : int, default 300
        Optimizer steps, on batches of 64.
    lr : float, default 0.01
        Learning rate of AdamW.
    seed : int, default 0
        Seed of the images, the initial weights and the batches.

    Returns
    -------
    ShapeCNN
        The trained network.
    """
    _validation.integer(steps, "steps", minimum=1)
    data = datasets.shapes(n, 8, seed=seed)
    model = ShapeCNN(len(datasets.SHAPES), seed=seed)
    opt = nn.AdamW(list(model.parameters()), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        i = rng.integers(0, n, 64)
        loss = nn.cross_entropy(model(data.images[i]), data.shape[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def shape_scenes(n: int, seed: int) -> tuple[FloatArray, IntArray]:
    """Images with two different shapes side by side.

    Parameters
    ----------
    n : int
        Number of scenes.
    seed : int
        Seed of the scenes.

    Returns
    -------
    images : numpy.ndarray
        ``(n, 8, 16, 3)`` pixels: one ``8 x 8`` image on the left, another on the right.
    labels : numpy.ndarray of int
        ``(n, 2)`` shape labels, left then right.

    Examples
    --------
    >>> images, labels = shape_scenes(5, seed=0)
    >>> images.shape, bool((labels[:, 0] != labels[:, 1]).all())
    ((5, 8, 16, 3), True)
    """
    _validation.integer(n, "n", minimum=1)
    pool = datasets.shapes(8 * n + 32, 8, seed=seed)
    half = len(pool.shape) // 2
    keep = np.flatnonzero(pool.shape[:half] != pool.shape[half:])[:n]
    images = np.concatenate([pool.images[keep], pool.images[keep + half]], axis=2)
    labels = np.stack([pool.shape[keep], pool.shape[keep + half]], axis=1)
    return images.astype(float), labels.astype(np.int64)


def grad_cam(model: ShapeCNN, images: FloatArray, target: int | IntArray) -> FloatArray:
    """The Grad-CAM map ``relu(sum_k alpha_k A^k)`` of one class.

    ``alpha_k`` is the average over positions of the gradient of the class logit with respect
    to channel ``A^k`` of the last convolutional layer.

    Parameters
    ----------
    model : ShapeCNN
        A network with ``features`` and ``head`` methods.
    images : numpy.ndarray
        ``(n, H, W, 3)`` pixels.
    target : int or numpy.ndarray of int
        The class to explain: one for all images, or ``(n,)``.

    Returns
    -------
    numpy.ndarray
        ``(n, H, W)`` non-negative evidence for the class.

    Examples
    --------
    >>> import numpy as np
    >>> grad_cam(ShapeCNN(), np.ones((2, 8, 16, 3)), 1).shape
    (2, 8, 16)
    """
    with nn.no_grad():
        activations = model.features(images).data
    a = nn.Tensor(activations, requires_grad=True)
    class_logit(model.head(a), target).backward()
    assert a.grad is not None
    alpha = a.grad.mean(axis=(2, 3), keepdims=True)
    out: FloatArray = np.maximum((alpha * activations).sum(axis=1), 0.0)
    return out
