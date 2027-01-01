"""Learning curves before deep learning: teacher-student perceptrons and least squares.

These are the solvable cases. A perceptron student learning a perceptron teacher has a
test error that is an exact function of ``alpha = P / N`` (Seung, Sompolinsky and Tishby
1992), and least squares has closed-form train and test errors that bracket a common
asymptote, the shape Cortes et al. (1993) fitted to predict a classifier's final error
from small training sets.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import CortesFit, FloatArray, LearningCurve
from generativeaikit.scaling.utils.optimize import least_squares

__all__ = [
    "fit_cortes",
    "hebb_theory",
    "least_squares_curve",
    "teacher_student_curve",
]


def hebb_theory(alpha: npt.ArrayLike) -> FloatArray:
    """Return the Hebb-rule test error ``arccos(R) / pi`` with ``R² = (2a/pi) / (1 + 2a/pi)``.

    The student ``w = sum_mu y_mu x_mu`` has overlap ``P sqrt(2 / pi)`` with the unit
    teacher and squared norm ``P² 2/pi + P N``, so its cosine with the teacher is ``R``.

    Parameters
    ----------
    alpha : array_like
        Training examples per input dimension, ``a = P / N >= 0``, of any shape.

    Returns
    -------
    numpy.ndarray
        Probability of misclassifying a new example, the shape of ``alpha``: 0.5 at
        ``alpha = 0``, falling to 0.

    References
    ----------
    Seung, H. S., Sompolinsky, H. and Tishby, N. (1992). Statistical mechanics of learning
    from examples. *Phys. Rev. A* 45, 6056.

    Examples
    --------
    >>> float(hebb_theory(0.0))
    0.5
    >>> bool(hebb_theory(100.0) < 0.05)
    True
    """
    a = 2.0 * np.asarray(alpha, dtype=np.float64) / np.pi
    return np.asarray(np.arccos(np.sqrt(a / (1.0 + a))) / np.pi)


def teacher_student_curve(
    alphas: npt.ArrayLike,
    *,
    n_inputs: int = 50,
    rule: Literal["hebb", "perceptron"] = "hebb",
    trials: int = 10,
    epochs: int = 100,
    seed: int = 0,
) -> LearningCurve:
    """Train a perceptron student on ``P = alpha N`` examples labelled by a random teacher.

    The test error of two perceptrons through the origin is exactly the angle between
    them over ``pi``, so it is computed from the weights, not from a test set.

    Parameters
    ----------
    alphas
        Examples per input, ``P / N``.
    n_inputs
        The input dimension ``N``.
    rule
        ``"hebb"`` (one pass, ``w = sum y x``, with :func:`hebb_theory` as the curve's
        theory) or ``"perceptron"`` (Rosenblatt's updates on mistakes until the training
        set is separated or ``epochs`` run out).
    trials
        Teachers averaged over.
    epochs
        Passes of the perceptron rule.
    seed
        Seed of the teachers and examples.

    Returns
    -------
    LearningCurve
        ``sizes`` are the ``alphas``.

    Examples
    --------
    >>> c = teacher_student_curve([1.0, 4.0], trials=20)
    >>> bool(np.all(np.abs(c.test_error - c.theory) < 0.03))
    True
    """
    integer(n_inputs, "n_inputs", minimum=1)
    integer(trials, "trials", minimum=1)
    integer(epochs, "epochs", minimum=1)
    check_seed(seed)
    if rule not in ("hebb", "perceptron"):
        raise ValueError("rule must be 'hebb' or 'perceptron'")
    a = np.asarray(alphas, dtype=np.float64).ravel()
    if np.any(a <= 0):
        raise ValueError("alphas must be positive")
    rng = np.random.default_rng(seed)
    train = np.zeros((trials, a.size))
    test = np.zeros((trials, a.size))
    for t in range(trials):
        teacher = rng.normal(size=n_inputs)
        teacher /= np.linalg.norm(teacher)
        for k, alpha in enumerate(a):
            P = max(1, round(alpha * n_inputs))
            X = rng.normal(size=(P, n_inputs))
            y = np.sign(X @ teacher)
            if rule == "hebb":
                w = y @ X
            else:
                w = np.zeros(n_inputs)
                for _ in range(epochs):
                    wrong = 0
                    for i in range(P):
                        if y[i] * (X[i] @ w) <= 0:
                            w += y[i] * X[i]
                            wrong += 1
                    if wrong == 0:
                        break
            cos = teacher @ w / max(np.linalg.norm(w), 1e-300)
            test[t, k] = np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi
            train[t, k] = np.mean(np.sign(X @ w) != y)
    theory = hebb_theory(a) if rule == "hebb" else None
    return LearningCurve(a, train.mean(0), test.mean(0), theory)


def least_squares_curve(
    sizes: npt.ArrayLike,
    *,
    dim: int = 10,
    noise: float = 1.0,
    trials: int = 200,
    seed: int = 0,
) -> LearningCurve:
    """Ordinary least squares on ``n`` noisy examples of a linear target in ``dim`` inputs.

    With Gaussian inputs and noise variance ``s²``, the expected training error is
    ``s² (1 - d / n)`` and the expected test error is ``s² (1 + d / (n - d - 1))``: both
    approach the noise floor ``s²``, one from below and one from above.

    Parameters
    ----------
    sizes
        Training-set sizes, each above ``dim + 1``.
    dim
        Number of inputs ``d``.
    noise
        Noise standard deviation ``s``.
    trials
        Datasets averaged over.
    seed
        Seed of the data.

    Returns
    -------
    LearningCurve
        The test error's closed form is ``theory``.

    Examples
    --------
    >>> c = least_squares_curve([20, 80], dim=5, trials=400)
    >>> bool(np.all(np.abs(c.test_error / c.theory - 1) < 0.1))
    True
    """
    integer(dim, "dim", minimum=1)
    integer(trials, "trials", minimum=1)
    positive(noise, "noise")
    check_seed(seed)
    n = np.asarray(sizes, dtype=np.int64).ravel()
    if np.any(n <= dim + 1):
        raise ValueError("every size must exceed dim + 1")
    rng = np.random.default_rng(seed)
    train = np.zeros(n.size)
    test = np.zeros(n.size)
    for k, m in enumerate(n):
        for _ in range(trials):
            w = rng.normal(size=dim)
            X = rng.normal(size=(m, dim))
            y = X @ w + noise * rng.normal(size=m)
            w_hat = np.linalg.lstsq(X, y, rcond=None)[0]
            train[k] += np.mean((X @ w_hat - y) ** 2)
            # expected squared error on a fresh (x, y): noise plus |w_hat - w|²
            test[k] += noise**2 + np.sum((w_hat - w) ** 2)
    theory = noise**2 * (1.0 + dim / (n - dim - 1.0))
    return LearningCurve(n.astype(np.float64), train / trials, test / trials, theory)


def fit_cortes(
    sizes: npt.ArrayLike, train_error: npt.ArrayLike, test_error: npt.ArrayLike
) -> CortesFit:
    """Fit test ``a + b n^-alpha`` and training ``a - c n^-beta`` with a shared ``a``.

    Cortes et al. extrapolated a classifier's large-data error ``a`` from both curves at
    small ``n``: the training error rises to ``a`` while the test error falls to it, so
    the two together pin the asymptote better than either alone.

    Parameters
    ----------
    sizes
        Training-set sizes (at least 3).
    train_error, test_error
        Errors at those sizes.

    Returns
    -------
    CortesFit
        The joint fit.

    References
    ----------
    Cortes, C., Jackel, L. D., Solla, S. A., Vapnik, V. and Denker, J. S. (1993).
    Learning curves: asymptotic values and rate of convergence. *NIPS* 6, 327-334.

    Examples
    --------
    >>> n = np.array([10.0, 20, 40, 80, 160])
    >>> fit = fit_cortes(n, 1 - 2 * n**-0.5, 1 + 3 * n**-0.8)
    >>> round(fit.asymptote, 6), round(fit.alpha, 6), round(fit.beta, 6)
    (1.0, 0.8, 0.5)
    """
    n = np.asarray(sizes, dtype=np.float64).ravel()
    tr = np.asarray(train_error, dtype=np.float64).ravel()
    te = np.asarray(test_error, dtype=np.float64).ravel()
    if not n.shape == tr.shape == te.shape:
        raise ValueError("sizes, train_error and test_error must have the same length")
    if n.size < 3 or np.any(n <= 0):
        raise ValueError("need at least 3 positive sizes")
    ln = np.log(n)

    def residual(p: FloatArray) -> FloatArray:
        a, lb, alpha, lc, beta = p
        return np.concatenate([a + np.exp(lb - alpha * ln) - te, a - np.exp(lc - beta * ln) - tr])

    a0 = float((tr[-1] + te[-1]) / 2)
    best: tuple[float, FloatArray] | None = None
    for alpha in (0.25, 0.5, 1.0):
        for beta in (0.25, 0.5, 1.0):
            gap_te = max(float(te[0] - a0), 1e-6)
            gap_tr = max(float(a0 - tr[0]), 1e-6)
            p0 = [a0, np.log(gap_te) + alpha * ln[0], alpha, np.log(gap_tr) + beta * ln[0], beta]
            p, cost = least_squares(residual, p0)
            if best is None or cost < best[0]:
                best = (cost, p)
    assert best is not None
    a, lb, alpha, lc, beta = (float(v) for v in best[1])
    return CortesFit(a, float(np.exp(lb)), alpha, float(np.exp(lc)), beta)
