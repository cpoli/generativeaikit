"""Disentanglement: latent traversals and the beta-VAE metric of Higgins et al. (2017).

Raising the KL weight :math:`\\beta` above 1 presses the posterior towards the factorial prior,
which encourages each latent unit to track one generating factor. The metric of Higgins et
al. tests this on data with known factors: hold one factor fixed across ``L`` pairs of
images, average :math:`|z_1 - z_2|` over the pairs, and ask a linear classifier which factor
was held fixed. A disentangled code leaves one coordinate nearly unchanged, so the factor
can be read off.

References
----------
Higgins, I., Matthey, L., Pal, A., Burgess, C., Glorot, X., Botvinick, M., Mohamed, S. and
Lerchner, A. (2017). beta-VAE: learning basic visual concepts with a constrained
variational framework. *ICLR*.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ... import _validation
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, IntArray
from ..utils.data import render_sprites
from .vae import VAE

__all__ = ["disentanglement_score", "factor_difference_batches", "latent_traversal"]


def latent_traversal(model: VAE, x: FloatArray, dim: int, values: Sequence[float]) -> FloatArray:
    """Decode the posterior mean of ``x`` with latent ``dim`` swept over ``values``.

    Parameters
    ----------
    model : VAE
        A trained model.
    x : numpy.ndarray
        One input, shape ``(data_dim,)``.
    dim : int
        The latent unit to vary.
    values : sequence of float
        The values it takes.

    Returns
    -------
    numpy.ndarray
        ``(len(values), data_dim)`` decoder means.

    Examples
    --------
    >>> import numpy as np
    >>> latent_traversal(VAE(4, 2, rng=0), np.ones(4), 1, [-2, 0, 2]).shape
    (3, 4)
    """
    _validation.array(x, "x", ndim=1, kind="f")
    _validation.integer(dim, "dim", minimum=0)
    if dim >= model.latent_dim:
        raise ValueError("dim must be below latent_dim")
    z = np.repeat(model.posterior_mean(x[None, :]), len(values), axis=0)
    z[:, dim] = np.asarray(values, dtype=np.float64)
    return model.mean(z)


def factor_difference_batches(
    encoder: Callable[[FloatArray], FloatArray],
    n_batches: int,
    pairs: int = 32,
    size: int = 8,
    positions: int = 5,
    scales: tuple[float, ...] = (0.7, 1.0, 1.4),
    seed: int = DEFAULT_SEED,
) -> tuple[FloatArray, IntArray]:
    """The training set of the beta-VAE metric: mean code differences and the fixed factor.

    Each batch draws a factor ``y`` uniformly, then ``pairs`` pairs of sprites (see
    :func:`~generativeaikit.autoencoders.sprites`) that agree on ``y`` and draw the other factors
    independently; its feature is :math:`\\tfrac1L \\sum_l |e(x_{1,l}) - e(x_{2,l})|`.

    Parameters
    ----------
    encoder : callable
        Maps ``(m, size * size)`` flattened images to ``(m, k)`` codes, e.g.
        :meth:`VAE.posterior_mean`.
    n_batches : int
        The number of (feature, label) examples.
    pairs : int
        ``L``, the pairs averaged per example.
    size : int
        The sprite side in pixels.
    positions : int
        The number of levels of each of the column and row factors.
    scales : tuple of float
        The blob widths in pixels, one per scale level.
    seed : int
        The seed of the factors and pairs.

    Returns
    -------
    features : numpy.ndarray
        ``(n_batches, k)`` mean absolute code differences.
    labels : numpy.ndarray
        ``(n_batches,)`` the index of the fixed factor: 0 column, 1 row, 2 scale.

    Examples
    --------
    >>> import numpy as np
    >>> f, y = factor_difference_batches(lambda x: x[:, :2], 5, pairs=4, seed=0)
    >>> f.shape, y.shape
    ((5, 2), (5,))
    """
    _validation.integer(n_batches, "n_batches", minimum=1)
    _validation.integer(pairs, "pairs", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    levels = np.array([positions, positions, len(scales)])
    labels = rng.integers(0, 3, size=n_batches).astype(np.int64)
    first = rng.integers(0, levels, size=(n_batches, pairs, 3))
    second = rng.integers(0, levels, size=(n_batches, pairs, 3))
    rows = np.arange(n_batches)
    second[rows, :, labels] = first[rows, :, labels]
    images = [
        render_sprites(f.reshape(-1, 3), size, positions, scales).reshape(-1, size * size)
        for f in (first, second)
    ]
    diff = np.abs(encoder(images[0]) - encoder(images[1]))
    out: FloatArray = diff.reshape(n_batches, pairs, -1).mean(axis=1)
    return out, labels


def _fit_softmax(
    x: FloatArray, y: IntArray, classes: int, steps: int = 500, lr: float = 0.5
) -> FloatArray:
    """Full-batch gradient descent on multinomial logistic regression with a bias column."""
    feats = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    weights = np.zeros((feats.shape[1], classes))
    onehot = np.eye(classes)[y]
    for _ in range(steps):
        logits = feats @ weights
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        weights -= lr * feats.T @ (p - onehot) / len(x)
    return weights


def disentanglement_score(
    encoder: Callable[[FloatArray], FloatArray],
    n_batches: int = 400,
    pairs: int = 32,
    size: int = 8,
    positions: int = 5,
    scales: tuple[float, ...] = (0.7, 1.0, 1.4),
    seed: int = DEFAULT_SEED,
) -> float:
    """The beta-VAE disentanglement metric: held-out accuracy of a linear factor classifier.

    The features of :func:`factor_difference_batches` are standardised and split in half; a
    softmax classifier fit on one half predicts the fixed factor of the other. Chance is
    one third; a code that keeps each factor in its own coordinates scores 1 (Higgins et al.
    2017, section 3).

    Parameters
    ----------
    encoder : callable
        Maps ``(m, size * size)`` flattened images to ``(m, k)`` codes, e.g.
        :meth:`VAE.posterior_mean`.
    n_batches : int
        The number of (feature, label) examples, at least 2; half are used to fit
        the classifier.
    pairs : int
        The number of sprite pairs averaged per example.
    size : int
        The sprite side in pixels.
    positions : int
        The number of levels of each of the column and row factors.
    scales : tuple of float
        The blob widths in pixels, one per scale level.
    seed : int
        The seed of the factors and pairs.

    Returns
    -------
    float
        The test accuracy in ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> float(disentanglement_score(lambda x: np.zeros((len(x), 2)), 60, pairs=4, seed=0)) < 0.6
    True
    """
    x, y = factor_difference_batches(encoder, n_batches, pairs, size, positions, scales, seed)
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)
    half = n_batches // 2
    if half < 1:
        raise ValueError("n_batches must be at least 2")
    weights = _fit_softmax(x[:half], y[:half], 3)
    test = np.concatenate([x[half:], np.ones((n_batches - half, 1))], axis=1)
    return float(((test @ weights).argmax(axis=1) == y[half:]).mean())
