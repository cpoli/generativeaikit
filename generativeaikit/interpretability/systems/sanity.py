"""Sanity checks for saliency maps (Adebayo et al. 2018).

An explanation of a trained network should change when its weights are replaced by random
ones. The cascading test randomizes the layers one by one from the output down and compares
each new map with the original.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray

__all__ = ["randomize_top_layers", "rank_correlation"]


def randomize_top_layers(mlp: nn.MLP, n_layers: int, seed: int = 0) -> nn.MLP:
    """A copy of ``mlp`` whose last ``n_layers`` weight matrices are shuffled.

    Shuffling keeps the distribution of the weights and destroys what was learned.

    Parameters
    ----------
    mlp : ~generativeaikit.neural.MLP
        The trained network, left unchanged.
    n_layers : int
        Number of layers to randomize, counted from the output.
    seed : int, default 0
        Seed of the shuffles; a layer gets the same shuffle for every ``n_layers``.

    Returns
    -------
    ~generativeaikit.neural.MLP
        The partly randomized copy.

    Raises
    ------
    ValueError
        If the network has fewer layers.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> m = nn.MLP([3, 4, 2], rng=0)
    >>> r = randomize_top_layers(m, 1)
    >>> [bool(np.array_equal(a.weight.data, b.weight.data)) for a, b in zip(m.layers, r.layers)]
    [True, False]
    """
    _validation.integer(n_layers, "n_layers", minimum=0)
    if n_layers > len(mlp.layers):
        raise ValueError(f"n_layers must be at most {len(mlp.layers)}, got {n_layers}")
    rng = np.random.default_rng(seed)
    out = deepcopy(mlp)
    for layer in out.layers[::-1][:n_layers]:
        w = layer.weight.data
        layer.weight.data = rng.permutation(w.ravel()).reshape(w.shape)
    return out


def _ranks(a: FloatArray) -> FloatArray:
    below = (a[:, None, :] < a[:, :, None]).sum(axis=2)
    ties = (a[:, None, :] == a[:, :, None]).sum(axis=2)
    out: FloatArray = below + (ties - 1) / 2
    return out


def rank_correlation(a: FloatArray, b: FloatArray) -> FloatArray:
    """Spearman correlation of each row of ``a`` with the same row of ``b``.

    Ties share their average rank, which matters for maps with many zeros.

    Parameters
    ----------
    a, b : numpy.ndarray
        ``(n, d)`` maps, one per row.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` correlations in ``[-1, 1]``; 0 for a constant row.

    Examples
    --------
    >>> import numpy as np
    >>> rank_correlation(np.array([[1.0, 2.0, 3.0]]), np.array([[1.0, 4.0, 9.0]])).tolist()
    [1.0]
    """
    a = _validation.array(np.asarray(a, dtype=float), "a", ndim=2)
    b = _validation.array(np.asarray(b, dtype=float), "b", ndim=2)
    ra, rb = _ranks(a), _ranks(b)
    ra, rb = ra - ra.mean(axis=1, keepdims=True), rb - rb.mean(axis=1, keepdims=True)
    scale = np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))
    out: FloatArray = (ra * rb).sum(axis=1) / np.where(scale > 0, scale, 1.0)
    return out
