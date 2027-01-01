"""Differentiable and adaptive augmentation for GANs on little data.

With few images the discriminator memorizes them, and its feedback to the generator
becomes useless. Augmenting only the real images teaches the generator the augmentations.
DiffAugment (Zhao et al. 2020) and ADA (Karras et al. 2020) augment *everything* the
discriminator sees, real and generated, in both players' steps, with the generator's
gradient passing through the augmentation.

This does not leak into the samples as long as the augmentation is invertible as a map
between *distributions*: a random quarter turn applied with probability ``p < 1`` has the
invertible matrix :func:`rotation_mixing`, while at ``p = 1`` the orientation is lost.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

__all__ = ["AUGMENTATIONS", "AdaptiveAugment", "diff_augment", "rotation_mixing"]

Array = npt.NDArray[np.float64]

AUGMENTATIONS = ("brightness", "translation", "cutout")
"""tuple of str: The operations of :func:`diff_augment`, in the order they are applied."""


def _brightness(x: nn.Tensor, on: Array, rng: np.random.Generator) -> nn.Tensor:
    shift = (rng.uniform(size=len(on)) - 0.5) * on
    return x + nn.Tensor(shift.reshape(-1, 1, 1, 1))


def _translation(x: nn.Tensor, on: Array, rng: np.random.Generator) -> nn.Tensor:
    b, _, h, w = x.shape
    reach = np.array([max(1, h // 8), max(1, w // 8)])
    shift = rng.integers(-reach, reach + 1, size=(b, 2)) * on[:, None].astype(np.int64)
    rows = np.arange(h)[None, :] - shift[:, :1]
    cols = np.arange(w)[None, :] - shift[:, 1:]
    inside = ((rows >= 0) & (rows < h))[:, :, None] & ((cols >= 0) & (cols < w))[:, None, :]
    moved = x.transpose(0, 2, 3, 1)[
        np.arange(b)[:, None, None], (rows % h)[:, :, None], (cols % w)[:, None, :]
    ]
    return moved.transpose(0, 3, 1, 2) * nn.Tensor(inside[:, None].astype(float))


def _cutout(x: nn.Tensor, on: Array, rng: np.random.Generator) -> nn.Tensor:
    b, _, h, w = x.shape
    top, left = rng.integers(0, h - h // 2 + 1, size=b), rng.integers(0, w - w // 2 + 1, size=b)
    rows, cols = np.arange(h)[None, :] - top[:, None], np.arange(w)[None, :] - left[:, None]
    hole = ((rows >= 0) & (rows < h // 2))[:, :, None] & ((cols >= 0) & (cols < w // 2))[:, None, :]
    return x * nn.Tensor(1.0 - (hole * on[:, None, None])[:, None])


_OPERATIONS = {"brightness": _brightness, "translation": _translation, "cutout": _cutout}


def diff_augment(
    x: nn.Tensor,
    rng: np.random.Generator,
    policy: Sequence[str] = AUGMENTATIONS,
    p: float = 1.0,
) -> nn.Tensor:
    """Augment each image at random, letting gradients through to ``x``.

    Parameters
    ----------
    x : ~generativeaikit.neural.Tensor
        ``(B, C, H, W)`` images.
    rng : Generator
        Source of the random operations.
    policy : sequence of {"brightness", "translation", "cutout"}
        Operations to apply, in this order: add a shift in ``[-0.5, 0.5)``; move by up to
        an eighth of the size (at least one pixel), filling with zeros; blank a rectangle
        of half the height and width. Zhao et al. (2020) also vary saturation and contrast.
    p : float
        Probability of each operation on each image.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        Same shape as `x`.

    Raises
    ------
    ValueError
        Unknown operation, or ``p`` outside ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor(np.ones((2, 1, 8, 8)))
    >>> cut = diff_augment(x, np.random.default_rng(0), ("cutout",))
    >>> cut.data.sum(axis=(1, 2, 3)).tolist()
    [48.0, 48.0]
    """
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    for name in policy:
        if name not in _OPERATIONS:
            raise ValueError(f"policy must be drawn from {AUGMENTATIONS}, not {name!r}")
        on = (rng.uniform(size=x.shape[0]) < p).astype(np.float64)
        x = _OPERATIONS[name](x, on, rng)
    return x


class AdaptiveAugment:
    """ADA: :func:`diff_augment` with a probability that follows the overfitting.

    The signal is ``r_t = E[sign D(x)]`` on augmented real images: 0 when the discriminator
    does not tell them from fakes, 1 when it is sure of every one. After each discriminator
    step ``p`` moves by `rate` towards the target, up when ``r_t`` is above it. Pass an
    instance as ``augment`` to :func:`train_gan`.

    Parameters
    ----------
    policy : sequence of {"brightness", "translation", "cutout"}
        Operations of :func:`diff_augment`.
    target : float
        Value of ``r_t`` to hold; 0.6 in the paper.
    rate : float
        Change of ``p`` per discriminator step.
    p_max : float
        Largest ``p``. Below 1 the augmentation cannot leak (see :func:`rotation_mixing`).
    smoothing : float
        Weight of the past in the running mean of ``r_t``.

    Attributes
    ----------
    p : float
        Current probability, 0 at the start.
    p_history, r_history : list of float
        ``p`` and the smoothed ``r_t`` after each discriminator step.

    Examples
    --------
    >>> import numpy as np
    >>> ada = AdaptiveAugment(rate=0.1, smoothing=0.0)
    >>> ada.update(np.array([2.0, 1.0, 3.0]))
    >>> ada.p
    0.1
    """

    def __init__(
        self,
        policy: Sequence[str] = AUGMENTATIONS,
        target: float = 0.6,
        rate: float = 0.005,
        p_max: float = 0.85,
        smoothing: float = 0.9,
    ) -> None:
        self.policy, self.target, self.rate = tuple(policy), target, rate
        self.p_max, self.smoothing = p_max, smoothing
        self.p = 0.0
        self.p_history: list[float] = []
        self.r_history: list[float] = []

    def __call__(self, x: nn.Tensor, rng: np.random.Generator) -> nn.Tensor:
        """Augment a batch with the current probability.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, C, H, W)`` images.
        rng : Generator
            Source of the random operations.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            Same shape as `x`.
        """
        return diff_augment(x, rng, self.policy, self.p)

    def update(self, real_logits: npt.ArrayLike) -> None:
        """Move ``p`` after a discriminator step.

        Parameters
        ----------
        real_logits : array_like
            ``(B,)`` discriminator outputs on the augmented real batch.
        """
        r = float(np.mean(np.sign(np.asarray(real_logits, dtype=np.float64))))
        if self.r_history:
            r = self.smoothing * self.r_history[-1] + (1 - self.smoothing) * r
        step = self.rate * float(np.sign(r - self.target))
        self.p = float(np.clip(self.p + step, 0.0, self.p_max))
        self.r_history.append(r)
        self.p_history.append(self.p)


def rotation_mixing(p: float) -> Array:
    """How "turn by a random multiple of 90 degrees with probability ``p``" mixes orientations.

    Parameters
    ----------
    p : float
        Probability of the turn, whose angle is uniform on 0, 90, 180 and 270 degrees.

    Returns
    -------
    ndarray
        ``(4, 4)`` matrix ``(1 - p) I + (p / 4) 1``, which maps the distribution of the
        orientations before the turn to the one after. Its eigenvalues are 1 and, three times,
        ``1 - p``: only ``p = 1`` destroys information.

    Raises
    ------
    ValueError
        ``p`` outside ``[0, 1]``.

    Examples
    --------
    >>> rotation_mixing(1.0)[0].tolist()
    [0.25, 0.25, 0.25, 0.25]
    """
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    mixing: Array = (1 - p) * np.eye(4) + p / 4 * np.ones((4, 4))
    return mixing
