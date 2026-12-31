"""Toy models of superposition (Elhage et al. 2022).

``n`` sparse features of decreasing importance are squeezed through ``m < n`` hidden
dimensions and read back as ``relu(W^T W x + b)``. Dense features get the ``m`` most
important a dimension each; as the features become sparser, the model packs more of them
than it has dimensions, in interfering but nearly orthogonal directions (often regular
polytopes). The *feature dimensionality* ``D_i = ||W_i||^2 / sum_j (W_i_hat . W_j)^2``
measures what fraction of a dimension feature ``i`` gets.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray
from generativeaikit.interpretability.systems.hooks import HookPoint

__all__ = [
    "ToyModel",
    "feature_dimensionality",
    "sparse_features",
    "train_toy_model",
]


class ToyModel(nn.Module):
    """``x -> h = x W -> relu(h W^T + b)`` with ``W`` of shape ``(n_features, n_hidden)``.

    Hook points: ``hook_hidden`` (the bottleneck ``h``).

    Parameters
    ----------
    n_features : int
        Number of input features.
    n_hidden : int
        Size of the bottleneck, smaller than ``n_features`` to force a choice.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> m = ToyModel(5, 2, seed=0)
    >>> m(nn.Tensor(np.ones((3, 5)))).shape, m.num_parameters()
    ((3, 5), 15)
    """

    def __init__(self, n_features: int, n_hidden: int, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(n_features, "n_features", minimum=1)
        _validation.integer(n_hidden, "n_hidden", minimum=1)
        rng = np.random.default_rng(seed)
        self.W = nn.Tensor(nn.xavier_normal((n_features, n_hidden), rng), requires_grad=True)
        self.b = nn.Tensor(np.zeros(n_features), requires_grad=True)
        self.hook_hidden = HookPoint()

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Compress ``x`` through the bottleneck and reconstruct it.

        Parameters
        ----------
        x : Tensor
            ``(n, n_features)`` features.

        Returns
        -------
        Tensor
            ``(n, n_features)`` reconstruction.
        """
        h = self.hook_hidden(x @ self.W)
        return nn.relu(h @ self.W.transpose() + self.b)


def sparse_features(n: int, n_features: int, sparsity: float, seed: int = 0) -> FloatArray:
    """Samples whose features are 0 with probability ``sparsity``, else ``U[0, 1]``.

    Parameters
    ----------
    n : int
        Number of samples.
    n_features : int
        Features per sample.
    sparsity : float
        Probability that a feature is off, from 0 (dense) to 1.
    seed : int, default 0
        Seed of the samples.

    Returns
    -------
    numpy.ndarray
        ``(n, n_features)`` samples.

    Examples
    --------
    >>> import numpy as np
    >>> x = sparse_features(1000, 4, 0.9, seed=0)
    >>> x.shape, bool(0.05 < (x > 0).mean() < 0.15)
    ((1000, 4), True)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.probability(sparsity, "sparsity")
    rng = np.random.default_rng(seed)
    on = rng.random((n, n_features)) >= sparsity
    out: FloatArray = on * rng.random((n, n_features))
    return out


def train_toy_model(
    n_features: int,
    n_hidden: int,
    sparsity: float,
    importance_decay: float = 0.9,
    steps: int = 1000,
    batch: int = 256,
    lr: float = 1e-2,
    seed: int = 0,
) -> ToyModel:
    """Train a :class:`ToyModel` on the importance-weighted squared error.

    The loss is ``mean_x sum_i I_i (x_i - x'_i)^2`` with ``I_i = importance_decay ** i``,
    so feature 0 matters most.

    Parameters
    ----------
    n_features : int
        Number of input features.
    n_hidden : int
        Size of the bottleneck.
    sparsity : float
        Probability that a feature is off, from 0 (dense) to 1.
    importance_decay : float, default 0.9
        Ratio of the importances of consecutive features; 1 makes them equal.
    steps : int, default 1000
        Optimizer steps.
    batch : int, default 256
        Fresh samples per step.
    lr : float, default 0.01
        Learning rate.
    seed : int, default 0
        Seed of the initial weights and the samples.

    Returns
    -------
    ToyModel
        The trained model.

    Examples
    --------
    >>> m = train_toy_model(2, 1, 0.0, steps=200, seed=0)
    >>> import numpy as np
    >>> bool(abs(m.W.data[0, 0]) > abs(m.W.data[1, 0]))
    True
    """
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    model = ToyModel(n_features, n_hidden, seed=seed)
    importance = nn.Tensor(importance_decay ** np.arange(n_features))
    opt = nn.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        x = sparse_features(batch, n_features, sparsity, seed=seed * 100_003 + step + 1)
        err = model(nn.Tensor(x)) - nn.Tensor(x)
        loss = (err * err * importance).sum(axis=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def feature_dimensionality(W: FloatArray) -> FloatArray:
    """``D_i = ||W_i||^2 / sum_j (W_i_hat . W_j)^2`` for the rows ``W_i`` of ``W`` ``(n, m)``.

    1 for a feature with a dimension to itself, 1/2 for an antipodal pair, ``m / n`` for
    ``n`` features sharing ``m`` dimensions evenly, and 0 for a feature not represented.

    Parameters
    ----------
    W : numpy.ndarray
        ``(n, m)`` embedding, one row per feature.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` dimensionalities in ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> feature_dimensionality(np.array([[1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])).tolist()
    [1.0, 0.5, 0.5]
    """
    W = _validation.array(np.asarray(W, dtype=float), "W", ndim=2)
    norm = np.linalg.norm(W, axis=1)
    unit = W / np.where(norm > 1e-12, norm, 1.0)[:, None]
    denom = ((unit @ W.T) ** 2).sum(axis=1)
    out: FloatArray = np.where(norm > 1e-12, norm**2 / np.where(denom > 0, denom, 1.0), 0.0)
    return out
