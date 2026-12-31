"""Rosenblatt's perceptron rule, Novikoff's mistake bound and Widrow-Hoff's LMS rule."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural.systems.history.base import LMSResult, PerceptronResult

__all__ = ["least_squares", "lms", "novikoff_bound", "perceptron", "perceptron_predict"]

Array = npt.NDArray[np.float64]


def _check_xy(X: np.ndarray, y: np.ndarray) -> None:
    _validation.array(X, "X", ndim=2)
    _validation.array(y, "y", shape=(X.shape[0],))


def _check_labels(y: np.ndarray) -> None:
    if not np.isin(y, (-1, 1)).all():
        raise ValueError("labels must be -1 or +1")


def perceptron(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 100,
    lr: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> PerceptronResult:
    """Train a perceptron with Rosenblatt's error-correction rule.

    Starting from zero, every misclassified sample (``y (w.x + b) <= 0``) moves the
    weights towards itself: ``w += lr * y * x`` and ``b += lr * y``. Samples are visited
    in a fresh seeded order each epoch, and training stops after an epoch without a
    mistake.

    Parameters
    ----------
    X : numpy.ndarray
        Inputs, shape ``(n, d)``.
    y : numpy.ndarray
        Labels in ``{-1, +1}``, shape ``(n,)``.
    epochs : int
        The most passes over the data.
    lr : float
        Step size; it rescales ``w`` and ``b`` together, so it never changes the
        sequence of mistakes from a zero start.
    seed : int

    Returns
    -------
    PerceptronResult

    References
    ----------
    F. Rosenblatt, "The perceptron: a probabilistic model for information storage and
    organization in the brain", *Psychological Review* 65(6), 386-408, 1958.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import perceptron
    >>> X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    >>> perceptron(X, np.array([-1.0, -1.0, -1.0, 1.0])).converged  # AND
    True
    >>> perceptron(X, np.array([-1.0, 1.0, 1.0, -1.0]), epochs=50).converged  # XOR
    False
    """
    _check_xy(X, y)
    _check_labels(y)
    _validation.integer(epochs, "epochs", minimum=1)
    _validation.positive(lr, "lr")
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    b = 0.0
    mistakes: list[int] = []
    for _ in range(epochs):
        count = 0
        for i in rng.permutation(len(X)):
            if y[i] * (X[i] @ w + b) <= 0:
                w = w + lr * y[i] * X[i]
                b += lr * float(y[i])
                count += 1
        mistakes.append(count)
        if count == 0:
            break
    return PerceptronResult(w, b, np.array(mistakes, dtype=np.int64), mistakes[-1] == 0)


def perceptron_predict(result: PerceptronResult, X: np.ndarray) -> Array:
    """Classify ``X`` with a trained perceptron: ``sign(w.x + b)``, with 0 mapped to -1.

    Parameters
    ----------
    result : PerceptronResult
        A trained perceptron.
    X : numpy.ndarray
        Inputs, of shape ``(n, d)``.

    Returns
    -------
    numpy.ndarray
        Predicted labels, -1 or 1, of shape ``(n,)``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import PerceptronResult, perceptron_predict
    >>> r = PerceptronResult(np.array([1.0, 1.0]), -1.5, np.array([0]), True)
    >>> perceptron_predict(r, np.array([[1.0, 1.0], [1.0, 0.0]]))
    array([ 1., -1.])
    """
    _validation.array(X, "X", shape=(None, len(result.weights)))
    out: Array = np.where(X @ result.weights + result.bias > 0, 1.0, -1.0)
    return out


def novikoff_bound(X: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: float) -> float:
    """Novikoff's bound ``(R / gamma)^2`` on the perceptron's total number of mistakes.

    ``R`` is the largest norm of an augmented input ``(x, 1)`` and ``gamma`` the
    smallest margin ``y (w.x + b) / ||(w, b)||`` of any separating hyperplane
    ``(weights, bias)``; the bound holds for every visiting order.

    Parameters
    ----------
    X : numpy.ndarray
        Inputs, of shape ``(n, d)``.
    y : numpy.ndarray
        Labels, -1 or 1, of shape ``(n,)``.
    weights : numpy.ndarray
        Weights of a separating hyperplane, of shape ``(d,)``.
    bias : float
        Its bias.

    Returns
    -------
    float
        Largest number of mistakes the perceptron can make.

    Raises
    ------
    ValueError
        ``(weights, bias)`` does not separate the data.

    References
    ----------
    A. B. J. Novikoff, "On convergence proofs on perceptrons", *Symposium on the
    Mathematical Theory of Automata* 12, 615-622, 1962.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import novikoff_bound
    >>> X = np.array([[1.0, 0.0], [-1.0, 0.0]])
    >>> round(novikoff_bound(X, np.array([1.0, -1.0]), np.array([1.0, 0.0]), 0.0), 10)
    2.0
    """
    _check_xy(X, y)
    _check_labels(y)
    _validation.array(weights, "weights", shape=(X.shape[1],))
    v = np.append(weights, bias)
    Xa = np.hstack([X, np.ones((len(X), 1))])
    gamma = float((y * (Xa @ v)).min() / np.linalg.norm(v))
    if gamma <= 0:
        raise ValueError("the hyperplane does not separate the data")
    R = float(np.max(np.linalg.norm(Xa, axis=1)))
    return (R / gamma) ** 2


def lms(
    X: np.ndarray,
    d: np.ndarray,
    lr: float = 0.01,
    epochs: int = 50,
    seed: int = DEFAULT_SEED,
) -> LMSResult:
    """Train ADALINE with the Widrow-Hoff least-mean-squares rule.

    Unlike the perceptron, the error is taken *before* the threshold: every sample
    moves the weights by ``lr * (d - (w.x + b)) * x``, a stochastic gradient step on
    the squared error, so the weights converge to the least-squares solution even when
    the classes overlap.

    Parameters
    ----------
    X : numpy.ndarray
        Inputs, shape ``(n, d)``.
    d : numpy.ndarray
        Desired outputs, shape ``(n,)``.
    lr : float
        Step size; it must be below ``2 / max ||(x, 1)||^2`` for stability.
    epochs : int
    seed : int
        Seed of the visiting order.

    Returns
    -------
    LMSResult

    References
    ----------
    B. Widrow and M. E. Hoff, "Adaptive switching circuits", *IRE WESCON Convention
    Record* 4, 96-104, 1960.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import lms
    >>> X = np.array([[0.0], [1.0], [2.0]])
    >>> r = lms(X, 2 * X[:, 0] + 1, lr=0.1, epochs=500)
    >>> round(float(r.weights[0]), 6), round(r.bias, 6)
    (2.0, 1.0)
    """
    _check_xy(X, d)
    _validation.positive(lr, "lr")
    _validation.integer(epochs, "epochs", minimum=1)
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    b = 0.0
    mse = np.empty(epochs)
    for epoch in range(epochs):
        for i in rng.permutation(len(X)):
            err = float(d[i] - (X[i] @ w + b))
            w = w + lr * err * X[i]
            b += lr * err
        mse[epoch] = np.mean((d - (X @ w + b)) ** 2)
    return LMSResult(w, b, mse)


def least_squares(X: np.ndarray, d: np.ndarray) -> tuple[Array, float]:
    """The weights and bias that minimize the squared error in closed form, LMS's target.

    Parameters
    ----------
    X : numpy.ndarray
        Inputs, of shape ``(n, d)``.
    d : numpy.ndarray
        Targets, of shape ``(n,)``.

    Returns
    -------
    weights : numpy.ndarray
        Of shape ``(d,)``.
    bias : float

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import least_squares
    >>> w, b = least_squares(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 3.0, 5.0]))
    >>> np.round(w, 10), round(b, 10)
    (array([2.]), 1.0)
    """
    _check_xy(X, d)
    Xa = np.hstack([X, np.ones((len(X), 1))])
    v = np.linalg.lstsq(Xa, d, rcond=None)[0]
    return np.asarray(v[:-1], dtype=np.float64), float(v[-1])
