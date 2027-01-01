"""Double descent: test error peaks where a model can just interpolate its training set.

Minimum-norm least squares on ``p`` random ReLU features of ``n`` noisy points fits the
noise exactly once ``p >= n``. At ``p = n`` the fit is forced through every point with the
fewest spare directions, so its norm and test error blow up; past the threshold the
minimum-norm solution spreads over more features and the test error falls again (Belkin
et al. 2019).

The same rise and fall appears along training time. :func:`epoch_wise_curve` follows
gradient flow on features of two scales: the fast ones are learned and then overfitted
before the slow ones are learned, which gives the error a second descent (Nakkiran et al.
2019).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import DoubleDescentCurve, EpochCurve

__all__ = ["epoch_wise_curve", "random_features_curve"]


def random_features_curve(
    features: npt.ArrayLike,
    *,
    n_train: int = 40,
    n_test: int = 500,
    dim: int = 5,
    noise: float = 0.3,
    trials: int = 20,
    seed: int = 0,
) -> DoubleDescentCurve:
    """Train and test error of min-norm regression on ``p`` random ReLU features.

    The target is ``y = w . x + noise`` with Gaussian ``x`` in ``dim`` dimensions. The
    features are ``relu(W x) / sqrt(p)`` with a fresh Gaussian ``W`` each trial, and the
    weights are ``pinv(Phi) y``, the least-squares fit for ``p < n`` and the minimum-norm
    interpolant for ``p >= n``.

    Parameters
    ----------
    features
        Feature counts ``p``.
    n_train, n_test
        Training and test points.
    dim
        Input dimension.
    noise
        Label noise standard deviation.
    trials
        Draws averaged over.
    seed
        Seed of the data and features.

    Returns
    -------
    DoubleDescentCurve
        The curves; the test error peaks near ``p = n_train``.

    References
    ----------
    Belkin, M., Hsu, D., Ma, S. and Mandal, S. (2019). Reconciling modern machine-learning
    practice and the classical bias-variance trade-off. *PNAS* 116(32), 15849-15854.

    Examples
    --------
    >>> c = random_features_curve([10, 40, 400], trials=10)
    >>> bool(c.test_error[1] > c.test_error[0] and c.test_error[1] > c.test_error[2])
    True
    >>> bool(c.train_error[2] < 1e-12)
    True
    """
    integer(n_train, "n_train", minimum=1)
    integer(n_test, "n_test", minimum=1)
    integer(dim, "dim", minimum=1)
    integer(trials, "trials", minimum=1)
    if not noise >= 0:
        raise ValueError("noise must be non-negative")
    check_seed(seed)
    p = np.asarray(features, dtype=np.int64).ravel()
    if np.any(p < 1):
        raise ValueError("features must be positive")
    rng = np.random.default_rng(seed)
    train = np.zeros(p.size)
    test = np.zeros(p.size)
    for _ in range(trials):
        w = rng.normal(size=dim) / np.sqrt(dim)
        X = rng.normal(size=(n_train, dim))
        Xt = rng.normal(size=(n_test, dim))
        y = X @ w + noise * rng.normal(size=n_train)
        yt = Xt @ w
        for k, m in enumerate(p):
            W = rng.normal(size=(dim, m)) / np.sqrt(dim)
            phi = np.maximum(X @ W, 0.0) / np.sqrt(m)
            phit = np.maximum(Xt @ W, 0.0) / np.sqrt(m)
            beta = np.linalg.pinv(phi) @ y
            train[k] += np.mean((phi @ beta - y) ** 2)
            test[k] += np.mean((phit @ beta - yt) ** 2)
    return DoubleDescentCurve(p, train / trials, test / trials, n_train)


def epoch_wise_curve(
    times: npt.ArrayLike,
    *,
    n_train: int = 100,
    dim: int = 50,
    slow: float = 1e-2,
    noise: float = 1.0,
    trials: int = 50,
    seed: int = 0,
) -> EpochCurve:
    """Errors along gradient flow when half of the features are learned slowly.

    Linear regression on ``dim`` Gaussian features, half with variance 1 and half with
    variance ``slow``. The fast half carries signal power 1 and the slow half 0.81. Gradient
    flow from zero weights is solved exactly in the singular basis of the training inputs,
    so a time of ``1e5`` costs no more than a time of 1.

    Parameters
    ----------
    times : array_like
        ``(T,)`` non-negative training times, learning rate times steps.
    n_train : int
        Training points.
    dim : int
        Features, at least 2; the first ``dim // 2`` are fast.
    slow : float
        Variance of the slow features, which sets how much later they are learned.
    noise : float
        Label noise standard deviation.
    trials : int
        Draws of the training set averaged over.
    seed : int
        Seed of the training sets.

    Returns
    -------
    EpochCurve
        Training error against the noisy labels and test error against the clean target.

    References
    ----------
    Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B. and Sutskever, I. (2021). Deep
    double descent: where bigger models and more data hurt. *J. Stat. Mech.* 2021, 124003.

    Examples
    --------
    >>> c = epoch_wise_curve([0.0, 1.3, 6.0, 180.0])
    >>> bool(c.test_error[1] < c.test_error[2] > c.test_error[3])
    True
    >>> bool(np.all(np.diff(c.train_error) < 0))
    True
    """
    integer(n_train, "n_train", minimum=1)
    integer(dim, "dim", minimum=2)
    integer(trials, "trials", minimum=1)
    positive(slow, "slow")
    if not noise >= 0:
        raise ValueError("noise must be non-negative")
    check_seed(seed)
    t = np.asarray(times, dtype=np.float64).ravel()
    if not np.all(t >= 0):
        raise ValueError("times must be non-negative")
    fast = dim // 2
    scale = np.where(np.arange(dim) < fast, 1.0, np.sqrt(slow))
    target = np.where(np.arange(dim) < fast, 1 / np.sqrt(fast), 0.9 / np.sqrt(dim - fast)) / scale
    rng = np.random.default_rng(seed)
    train, test = np.zeros(t.size), np.zeros(t.size)
    for _ in range(trials):
        X = rng.normal(size=(n_train, dim)) * scale
        y = X @ target + noise * rng.normal(size=n_train)
        U, S, Vt = np.linalg.svd(X / np.sqrt(n_train), full_matrices=False)
        progress = -np.expm1(-(S**2) * t[:, None])
        weights = (progress * (U.T @ y) / (S * np.sqrt(n_train))) @ Vt
        train += np.mean((weights @ X.T - y) ** 2, axis=1)
        test += np.sum(((weights - target) * scale) ** 2, axis=1)
    return EpochCurve(times=t, train_error=train / trials, test_error=test / trials)
