"""Scaling laws for routed models, which use a few of their parameters on each input.

A mixture of experts can add parameters without adding computation. Clark et al. (2022) fit
the loss of such models with one law in two variables, the parameters ``N`` an input passes
through and the number of experts ``E``. It gives each routed model an *effective parameter
count*: the size of the dense model with the same loss.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import FloatArray, RoutedFit
from generativeaikit.scaling.systems.fitting import _positive, _rmse
from generativeaikit.scaling.utils.optimize import least_squares

__all__ = ["fit_routed", "routed_regression_loss"]


def _target(X: FloatArray) -> FloatArray:
    """Smooth function on the square that the routed models learn."""
    x, y = X.T
    return np.asarray(np.sin(4 * x) * np.cos(3 * y) + np.sin(5 * x * y))


def routed_regression_loss(
    features: npt.ArrayLike,
    experts: npt.ArrayLike,
    *,
    n_train: int = 4000,
    n_test: int = 2000,
    noise: float = 0.5,
    ridge: float = 1e-4,
    trials: int = 5,
    seed: int = 0,
) -> FloatArray:
    """Loss of a regression routed to one of ``E`` experts by the nearest centroid.

    Inputs are points of a square. Each expert is ridge regression on its own ``N`` random
    ReLU features and trains on the inputs routed to it, so every input uses ``N`` weights
    however many experts there are.

    Parameters
    ----------
    features : array_like
        ``(A,)`` features per expert ``N``.
    experts : array_like
        ``(B,)`` expert counts ``E``.
    n_train : int
        Training points, shared among the experts.
    n_test : int
        Test points.
    noise : float
        Label noise standard deviation; its square is the lowest possible loss.
    ridge : float
        Weight penalty.
    trials : int
        Draws averaged over.
    seed : int
        Seed of the data, centroids and features.

    Returns
    -------
    numpy.ndarray
        ``(A, B)`` mean squared errors on noisy test labels.

    Examples
    --------
    >>> loss = routed_regression_loss([8, 64], [1, 8], trials=2)
    >>> gain = loss[:, 0] / loss[:, 1]
    >>> bool(gain[0] > gain[1] > 1)  # routing helps small experts more
    True
    """
    N = np.asarray(features, dtype=np.int64).ravel()
    E = np.asarray(experts, dtype=np.int64).ravel()
    if np.any(N < 1) or np.any(E < 1):
        raise ValueError("features and experts must be at least 1")
    integer(n_train, "n_train", minimum=1)
    integer(n_test, "n_test", minimum=1)
    integer(trials, "trials", minimum=1)
    positive(ridge, "ridge")
    if not noise >= 0:
        raise ValueError("noise must be non-negative")
    check_seed(seed)
    out = np.zeros((N.size, E.size))
    for trial in range(trials):
        for j, count in enumerate(E):
            rng = np.random.default_rng([seed, trial, j])
            X = rng.uniform(-1, 1, (n_train + n_test, 2))
            clean = _target(X)
            y = clean[:n_train] + noise * rng.normal(size=n_train)
            centres = rng.uniform(-1, 1, (count, 2))
            route = np.argmin(((X[:, None] - centres) ** 2).sum(-1), axis=1)
            for i, width in enumerate(N):
                predicted = np.zeros(n_train + n_test)
                for e in range(count):
                    mine = np.flatnonzero(route == e)
                    W, b = rng.normal(size=(2, width)), rng.uniform(-1, 1, width)
                    phi = np.maximum(X[mine] @ W + b, 0) / np.sqrt(width)
                    seen = mine < n_train
                    gram = phi[seen].T @ phi[seen] + ridge * n_train / count * np.eye(width)
                    weights = np.linalg.solve(gram, phi[seen].T @ y[mine[seen]])
                    predicted[mine] = phi @ weights
                out[i, j] += np.mean((predicted - clean)[n_train:] ** 2) + noise**2
    return out / trials


def fit_routed(N: npt.ArrayLike, E: npt.ArrayLike, loss: npt.ArrayLike) -> RoutedFit:
    """Fit Clark et al.'s law to the losses of a set of routed models.

    For given ``E_start`` and ``E_max`` the law is linear in its other four constants, so
    the search runs over those two alone.

    Parameters
    ----------
    N : array_like
        ``(R,)`` parameters each input passes through, at least two values.
    E : array_like
        ``(R,)`` expert counts, at least three values, the smallest 1 or more.
    loss : array_like
        ``(R,)`` losses, at least eight.

    Returns
    -------
    RoutedFit
        The fitted law.

    References
    ----------
    Clark, A. et al. (2022). Unified scaling laws for routed language models.
    arXiv:2202.01169.

    Examples
    --------
    >>> true = RoutedFit(a=-0.1, b=-0.1, c=0.02, d=1.0, E_start=2.0, E_max=200.0, rmse=0.0)
    >>> N, E = (g.ravel() for g in np.meshgrid([1e2, 1e3, 1e4], [1, 4, 16, 64, 256]))
    >>> fit = fit_routed(N, E, true.predict(N, E))
    >>> round(fit.a, 3), round(float(np.log10(fit.cutoff)), 2)
    (-0.1, 5.0)
    """
    n, experts, y = _positive(N, "N"), _positive(E, "E"), _positive(loss, "loss")
    if not n.shape == experts.shape == y.shape or y.size < 8:
        raise ValueError("N, E and loss must be equally long, with at least 8 runs")
    if np.unique(n).size < 2 or np.unique(experts).size < 3 or np.min(experts) < 1:
        raise ValueError("need two values of N and three of E, with E >= 1")
    ln, ly = np.log10(n), np.log10(y)

    def solve(p: FloatArray) -> tuple[RoutedFit, FloatArray]:
        start = float(np.exp(np.clip(p[0], -5, 10)))
        top = start * (1 + float(np.exp(np.clip(p[1], -5, 20))))
        law = RoutedFit(0.0, 0.0, 0.0, 0.0, start, top, 0.0)
        le = np.log10(law.saturate(experts))
        design = np.stack([ln, le, ln * le, np.ones(n.size)], axis=1)
        k = np.linalg.lstsq(design, ly, rcond=None)[0]
        error = np.asarray(design @ k - ly)
        a, b, c, d = (float(v) for v in k)
        return RoutedFit(a, b, c, d, start, top, _rmse(error)), error

    starts = [(s, t) for s in (0.0, 1.0, 2.0) for t in (1.0, 3.0, 6.0)]
    fits = [least_squares(lambda p: solve(p)[1], s, max_iter=100) for s in starts]
    return solve(min(fits, key=lambda fit: fit[1])[0])[0]
