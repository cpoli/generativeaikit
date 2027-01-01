"""Feature matching and minibatch discrimination (Salimans et al. 2016, sec. 3.1-3.2).

**Feature matching** replaces the generator's objective by matching the mean of an
intermediate discriminator layer ``f``,

.. math::

    L_G = \\big\\| \\mathbb{E}_{x \\sim p_{data}} f(x) - \\mathbb{E}_z f(G(z)) \\big\\|_2^2,

a moment-matching target that does not move when the discriminator overfits.

**Minibatch discrimination** lets the discriminator look at a whole batch. A tensor
``T`` maps the features ``f(x_i)`` to ``B`` rows ``M_{i,b}`` of length ``C``, and

.. math::

    o(x_i)_b = \\sum_j \\exp(-\\| M_{i,b} - M_{j,b} \\|_{L_1}),

which is near ``n`` for a collapsed batch (all samples alike) and near 1 for a diverse
one. The ``o`` features are appended to ``f(x_i)``, so a collapsed generator is easy
to spot.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.adversarial.systems.losses import abs_, leaky_relu
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["MinibatchCritic", "MinibatchDiscrimination", "feature_matching_loss"]


def feature_matching_loss(real: nn.Tensor, fake: nn.Tensor) -> nn.Tensor:
    """``|mean_i real_i - mean_i fake_i|^2`` over the batch axis of two ``(B, k)`` features.

    Parameters
    ----------
    real, fake : ~generativeaikit.neural.Tensor
        ``(B, k)`` discriminator features of a real and a generated batch. The batch sizes may
        differ.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        The scalar squared distance between the two batch means.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> feature_matching_loss(nn.Tensor([[1.0, 2.0], [3.0, 2.0]]), nn.Tensor([[0.0, 0.0]])).item()
    8.0
    """
    gap = nn.mean(real, axis=0) - nn.mean(fake, axis=0)
    return (gap * gap).sum()


class MinibatchDiscrimination(nn.Module):
    """Appends ``B`` batch-similarity features to each row (Salimans et al. 2016, sec. 3.2).

    Parameters
    ----------
    in_features : int
        Width ``A`` of the input features.
    kernels : int
        Number ``B`` of similarity features.
    dims : int
        Length ``C`` of each row ``M_{i,b}``.
    rng : Generator or int
        Initialization of ``T`` (``A x B C``, normal with std 0.1).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> mbd = MinibatchDiscrimination(3, kernels=2, dims=4, rng=0)
    >>> same = mbd(nn.Tensor(np.ones((5, 3))))
    >>> same.shape, same.data[0, 3:].tolist()
    ((5, 5), [5.0, 5.0])
    """

    def __init__(
        self, in_features: int, kernels: int, dims: int, rng: np.random.Generator | int = 0
    ) -> None:
        super().__init__()
        gen = np.random.default_rng(rng)
        self.kernels, self.dims = kernels, dims
        self.T = nn.Tensor(0.1 * gen.normal(size=(in_features, kernels * dims)), True)

    def similarity(self, x: nn.Tensor) -> nn.Tensor:
        """The ``(n, B)`` features ``o(x_i)_b``, including the ``j = i`` term ``1``.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(n, A)`` features of one batch.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(n, B)`` similarities, between 1 (no row alike) and ``n`` (all rows equal).
        """
        n = x.shape[0]
        M = (x @ self.T).reshape(n, self.kernels, self.dims)
        diff = M.reshape(n, 1, self.kernels, self.dims) - M.reshape(1, n, self.kernels, self.dims)
        out: nn.Tensor = nn.exp(-abs_(diff).sum(axis=3)).sum(axis=1)
        return out

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Append the similarity features, ``[x, o(x)]``.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(n, A)`` features of one batch.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(n, A + B)``: the features followed by their similarities.
        """
        return nn.concat([x, self.similarity(x)], axis=1)


class MinibatchCritic(nn.Module):
    """A leaky-ReLU discriminator with minibatch discrimination before its output layer.

    Parameters
    ----------
    sizes : sequence of int
        Input dimension and hidden widths, e.g. ``[2, 32, 32]``.
    kernels, dims : int
        Shape of the :class:`MinibatchDiscrimination` layer.
    rng : Generator or int
        Initialization.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> D = MinibatchCritic([2, 8], kernels=3, dims=2, rng=0)
    >>> D(nn.Tensor(np.zeros((4, 2)))).shape, D.features(nn.Tensor(np.zeros((4, 2)))).shape
    ((4,), (4, 8))
    """

    def __init__(
        self,
        sizes: Sequence[int],
        kernels: int = 8,
        dims: int = 4,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError("sizes needs an input dimension and at least one hidden width")
        gen = np.random.default_rng(rng)
        self.layers = [nn.Linear(a, b, rng=gen) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        self.mbd = MinibatchDiscrimination(sizes[-1], kernels, dims, rng=gen)
        self.out = nn.Linear(sizes[-1] + kernels, 1, rng=gen)

    def features(self, x: nn.Tensor) -> nn.Tensor:
        """The last hidden layer ``f(x)``, before minibatch discrimination.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(n, d)`` inputs.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(n, k)`` activations, with ``k`` the last hidden width.
        """
        h = x
        for layer in self.layers:
            h = leaky_relu(layer(h))
        return h

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Score a batch; each logit depends on all of its rows.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(n, d)`` inputs, judged as one batch.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(n,)`` logits, positive for real.
        """
        logits: nn.Tensor = self.out(self.mbd(self.features(x)))
        return logits.reshape(-1)
