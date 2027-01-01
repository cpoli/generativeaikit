"""The projection discriminator and self-attention layers of large conditional GANs.

Miyato and Koyama (2018) write the optimal conditional logit as
``log q(y|x)/p(y|x) + log q(x)/p(x)``. When both class posteriors are log-linear in
features ``phi(x)``, it has the form

.. math::

    f(x, y) = v_y^\\top \\phi(x) + \\psi(\\phi(x)),

so the label enters through an inner product rather than by concatenation. The
self-attention GAN (Zhang et al. 2019) combines it with the hinge loss and with an
attention layer, which relates distant parts of an image in a single step.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.systems.losses import leaky_relu
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["ProjectionDiscriminator", "SelfAttention2d"]

Array = npt.NDArray[np.float64]


class ProjectionDiscriminator(nn.Module):
    """An MLP discriminator ``v_y . phi(x) + psi(phi(x))`` with one vector ``v_y`` per class.

    It takes the one-hot label appended to the sample, as :func:`condition` does, so it
    fits :func:`train_gan` with ``num_classes``.

    Parameters
    ----------
    sizes : sequence of int
        Widths of ``phi``, from the sample dimension to the feature dimension.
    num_classes : int
        Number of labels.
    rng : Generator or int
        Initialization seed.

    Raises
    ------
    ValueError
        Fewer than two sizes.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> D = ProjectionDiscriminator([2, 8, 8], num_classes=3, rng=0)
    >>> D(nn.Tensor(np.zeros((4, 2 + 3)))).shape
    (4,)
    """

    def __init__(
        self,
        sizes: Sequence[int],
        num_classes: int,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("sizes must hold the input and the feature dimension")
        _validation.integer(num_classes, "num_classes", minimum=1)
        gen = np.random.default_rng(rng)
        self.num_classes = num_classes
        self.layers = [nn.Linear(a, b, rng=gen) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        self.psi = nn.Linear(sizes[-1], 1, rng=gen)
        self.embedding = nn.Linear(num_classes, sizes[-1], bias=False, rng=gen)

    def features(self, x: nn.Tensor) -> nn.Tensor:
        """The features ``phi(x)``.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, d)`` samples without labels.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, sizes[-1])`` features.
        """
        for layer in self.layers:
            x = leaky_relu(layer(x))
        return x

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Score samples with their labels.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, d + num_classes)``: samples followed by one-hot labels.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B,)`` logits, positive for real.
        """
        d = x.shape[1] - self.num_classes
        phi = self.features(x[:, :d])
        out: nn.Tensor = self.psi(phi).reshape(-1) + (self.embedding(x[:, d:]) * phi).sum(axis=1)
        return out


class SelfAttention2d(nn.Module):
    """The SAGAN layer ``gamma * o + x``, where ``o`` attends over all positions of ``x``.

    Queries, keys and values are 1x1 convolutions and the learned ``gamma`` starts at 0, so
    a new layer is the identity (Zhang et al. 2019, sec. 3).

    Parameters
    ----------
    channels : int
        Feature maps in and out.
    reduced : int, optional
        Query and key channels; ``max(1, channels // 8)``, the paper's choice, by default.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> layer, x = SelfAttention2d(8, rng=0), nn.Tensor(np.ones((2, 8, 4, 4)))
    >>> layer.attention(x).shape, bool(np.allclose(layer(x).data, x.data))
    ((2, 16, 16), True)
    """

    def __init__(
        self,
        channels: int,
        reduced: int | None = None,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        gen = np.random.default_rng(rng)
        reduced = max(1, channels // 8) if reduced is None else reduced
        self.query = nn.Conv2d(channels, reduced, 1, rng=gen)
        self.key = nn.Conv2d(channels, reduced, 1, rng=gen)
        self.value = nn.Conv2d(channels, channels, 1, rng=gen)
        self.gamma = nn.Tensor(np.zeros(1), True)

    def attention(self, x: nn.Tensor) -> nn.Tensor:
        """The attention map.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, channels, H, W)`` feature maps.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, H * W, H * W)``: row ``i`` holds the weights, summing to 1, with which
            position ``i`` (row-major) reads every position.
        """
        b = x.shape[0]
        q = self.query(x)
        k = self.key(x).reshape(b, q.shape[1], -1)
        scores = nn.matmul(q.reshape(b, q.shape[1], -1).transpose(0, 2, 1), k)
        return nn.softmax(scores, axis=-1)

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Add the attended values to the input.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, channels, H, W)`` feature maps.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            Same shape as `x`.
        """
        b, c = x.shape[:2]
        v = self.value(x).reshape(b, c, -1).transpose(0, 2, 1)
        o = nn.matmul(self.attention(x), v).transpose(0, 2, 1).reshape(*x.shape)
        return self.gamma * o + x
