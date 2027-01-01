"""Rank collapse: what depth does to attention without skip connections."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.attention.utils.heads import Array, probabilities

__all__ = ["rank_collapse", "rank_one_distance"]


def rank_one_distance(x: npt.ArrayLike) -> float:
    """How far the tokens are from being all equal: ``min_v |X - 1 v^T|_F / |X|_F``.

    Parameters
    ----------
    x : array_like
        ``(n, d)`` token vectors.

    Returns
    -------
    float
        0 when every row is the same vector, 1 when the rows average to zero.

    Examples
    --------
    >>> rank_one_distance([[1.0, 2.0], [1.0, 2.0]]), rank_one_distance([[1.0], [-1.0]])
    (0.0, 1.0)
    """
    a = np.asarray(x, dtype=float)
    _validation.array(a, "x", ndim=2)
    return float(np.linalg.norm(a - a.mean(0)) / np.linalg.norm(a))


def rank_collapse(
    depth: int,
    n_tokens: int = 32,
    d_model: int = 32,
    n_heads: int = 1,
    skip: bool = False,
    seed: int = 0,
) -> Array:
    """Push random tokens through random attention layers and track how alike they become.

    Every layer draws Gaussian projections of variance ``1 / d_model``. Without ``skip``
    the layer output replaces the tokens; they are rescaled to unit mean square after each
    layer, which does not change the distance.

    Parameters
    ----------
    depth : int
        The number of layers.
    n_tokens : int
        The number of tokens (default 32).
    d_model : int
        The width of a token (default 32); must be divisible by ``n_heads``.
    n_heads : int
        The number of heads (default 1).
    skip : bool
        Add each layer's input to its output (default ``False``).
    seed : int
        The seed of the tokens and the weights.

    Returns
    -------
    numpy.ndarray
        ``(depth + 1,)`` values of :func:`rank_one_distance`, the input first.

    Raises
    ------
    ValueError
        ``n_heads`` does not divide ``d_model``.

    References
    ----------
    Y. Dong, J.-B. Cordonnier and A. Loukas, "Attention is not all you need: pure attention
    loses rank doubly exponentially with depth", *ICML*, 2021.

    Examples
    --------
    >>> pure, skipped = rank_collapse(6), rank_collapse(6, skip=True)
    >>> bool(pure[-1] < 1e-6), bool(skipped[-1] > 0.3)
    (True, True)
    """
    _validation.integer(depth, "depth", minimum=1)
    _validation.integer(n_tokens, "n_tokens", minimum=2)
    if d_model % n_heads:
        raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
    rng = np.random.default_rng(seed)
    d = d_model // n_heads

    def weight(a: int, b: int) -> Array:
        return rng.normal(0.0, 1.0 / np.sqrt(a), (a, b))

    x = rng.normal(size=(n_tokens, d_model))
    out = [rank_one_distance(x)]
    for _ in range(depth):
        heads = []
        for _ in range(n_heads):
            q, k, v = (x @ weight(d_model, d) for _ in range(3))
            heads.append(probabilities(q, k) @ v)
        y = np.concatenate(heads, axis=-1) @ weight(d_model, d_model)
        x = x + y if skip else y
        x = x / np.sqrt((x**2).mean())
        out.append(rank_one_distance(x))
    return np.asarray(out)
