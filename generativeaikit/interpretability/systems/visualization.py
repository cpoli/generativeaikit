"""Feature visualization by activation maximization (Erhan et al. 2009, Olah et al. 2017).

Instead of asking which pixels of one image matter to a unit, search for the image the unit
likes best, by gradient ascent on the pixels. Without a penalty the search ends in
high-frequency patterns; a smoothness penalty trades some activation for a readable image.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FeatureVisualization, FloatArray

__all__ = ["maximize_activation", "roughness"]


def roughness(images: FloatArray) -> FloatArray:
    """Sum of squared differences between neighbouring pixels.

    Parameters
    ----------
    images : numpy.ndarray
        ``(n, H, W, channels)`` pixels.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` roughnesses, 0 for a uniform image.

    Examples
    --------
    >>> import numpy as np
    >>> roughness(np.ones((2, 8, 8, 3))).tolist()
    [0.0, 0.0]
    """
    images = _validation.array(np.asarray(images, dtype=float), "images", ndim=4)
    down, across = np.diff(images, axis=1), np.diff(images, axis=2)
    out: FloatArray = (down**2).sum(axis=(1, 2, 3)) + (across**2).sum(axis=(1, 2, 3))
    return out


def maximize_activation(
    unit: Callable[[nn.Tensor], nn.Tensor],
    shape: tuple[int, int, int] = (8, 8, 3),
    smoothness: float = 0.0,
    steps: int = 200,
    lr: float = 0.05,
    seed: int = 0,
) -> FeatureVisualization:
    """Gradient ascent on the pixels, from a nearly uniform grey image.

    Maximizes ``unit(x) - smoothness * roughness(x)`` with Adam, keeping pixels in ``[0, 1]``.

    Parameters
    ----------
    unit : callable
        Maps a ``(1, H * W * channels)`` tensor to the activation, a tensor of one element.
    shape : tuple of int, optional
        Height, width and channels of the image; 8, 8 and 3 by default.
    smoothness : float, default 0.0
        Weight of the roughness penalty.
    steps : int, default 200
        Optimizer steps.
    lr : float, default 0.05
        Learning rate of Adam.
    seed : int, default 0
        Seed of the starting image.

    Returns
    -------
    FeatureVisualization
        The image, its activation and its roughness.

    Raises
    ------
    ValueError
        If ``smoothness`` is negative.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> w = nn.Tensor(np.array([[1.0], [-1.0]]))
    >>> maximize_activation(lambda x: x @ w, (1, 2, 1)).image.ravel().tolist()
    [1.0, 0.0]
    """
    _validation.integer(steps, "steps", minimum=1)
    if smoothness < 0:
        raise ValueError(f"smoothness must be non-negative, got {smoothness}")
    start = np.random.default_rng(seed).uniform(0.45, 0.55, (1, int(np.prod(shape))))
    x = nn.Tensor(start, requires_grad=True)
    opt = nn.Adam([x], lr=lr)
    for _ in range(steps):
        image = x.reshape(1, *shape)
        down = image[:, 1:] - image[:, :-1]
        across = image[:, :, 1:] - image[:, :, :-1]
        penalty = (down * down).sum() + (across * across).sum()
        loss = smoothness * penalty - unit(x).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        x.data = x.data.clip(0.0, 1.0)
    found = x.data.reshape(shape)
    return FeatureVisualization(
        image=found,
        activation=float(unit(nn.Tensor(x.data)).data.sum()),
        roughness=float(roughness(found[None])[0]),
    )
