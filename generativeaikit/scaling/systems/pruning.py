"""Data pruning: choosing examples can beat the power law of random sampling.

More random data help slowly because most new examples teach a good model nothing. Sorscher
et al. (2022) study a student perceptron that learns a teacher from the examples left after
pruning by margin, the distance to the teacher's decision boundary. With much data the best
policy keeps the hard examples near the boundary, and the error falls faster than any power
of the kept data; with little data it keeps the easy ones.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import FloatArray

__all__ = ["pruned_perceptron_error"]


def _logistic_fit(X: FloatArray, y: FloatArray, ridge: float) -> FloatArray:
    """Weights of ridge logistic regression on labels ``+-1``, by Newton's method."""
    n, dim = X.shape
    Z, w = X * y[:, None], np.zeros(dim)
    for _ in range(25):
        wrong = 1 / (1 + np.exp(np.clip(Z @ w, -500, 500)))
        gradient = ridge * w - Z.T @ wrong / n
        hessian = (Z * (wrong * (1 - wrong))[:, None]).T @ Z / n + ridge * np.eye(dim)
        step = np.linalg.solve(hessian, gradient)
        w = w - step
        if np.linalg.norm(step) < 1e-6 * (1 + np.linalg.norm(w)):
            break
    return np.asarray(w)


def pruned_perceptron_error(
    kept: npt.ArrayLike,
    keep_fraction: float,
    *,
    keep: str = "hard",
    dim: int = 50,
    trials: int = 20,
    ridge: float = 1e-5,
    seed: int = 0,
) -> FloatArray:
    """Test error of a student perceptron trained on a pruned data set.

    For each size, ``kept * dim / keep_fraction`` Gaussian examples are labelled by a random
    teacher and ranked by their margin, and the student is fitted to the ``kept * dim``
    hardest or easiest. Compare fractions at equal ``kept``: the training cost is the same.

    Parameters
    ----------
    kept : array_like
        Training examples per dimension after pruning.
    keep_fraction : float
        Share of the examples kept, in ``(0, 1]``; 1 is random sampling.
    keep : {"hard", "easy"}
        Keep the smallest or the largest margins.
    dim : int
        Input dimension.
    trials : int
        Draws averaged over.
    ridge : float
        Weight penalty of the student's logistic loss. A small one makes it nearly the
        maximum-margin classifier.
    seed : int
        Seed of the teachers and examples.

    Returns
    -------
    numpy.ndarray
        Probability of disagreeing with the teacher, one value per ``kept``.

    References
    ----------
    Sorscher, B., Geirhos, R., Shekhar, S., Ganguli, S. and Morcos, A. S. (2022). Beyond
    neural scaling laws: beating power law scaling via data pruning. *NeurIPS*.

    Examples
    --------
    >>> random, hard = (pruned_perceptron_error([8], f, trials=5) for f in (1.0, 0.2))
    >>> bool(hard[0] < random[0] / 3)
    True
    """
    alpha = np.asarray(kept, dtype=np.float64).ravel()
    integer(dim, "dim", minimum=2)
    integer(trials, "trials", minimum=1)
    positive(ridge, "ridge")
    check_seed(seed)
    if not 0 < keep_fraction <= 1:
        raise ValueError("keep_fraction must be in (0, 1]")
    if keep not in ("hard", "easy"):
        raise ValueError("keep must be 'hard' or 'easy'")
    sizes = np.rint(alpha * dim).astype(np.int64)
    if np.any(sizes < 1):
        raise ValueError("kept must leave at least one example")
    out = np.zeros(sizes.size)
    for i, size in enumerate(sizes):
        rng = np.random.default_rng([seed, i])
        for _ in range(trials):
            teacher = rng.normal(size=dim)
            teacher /= np.linalg.norm(teacher)
            X = rng.normal(size=(max(int(size), round(size / keep_fraction)), dim))
            margin = X @ teacher
            order = np.argsort(np.abs(margin))
            chosen = order[:size] if keep == "hard" else order[-size:]
            w = _logistic_fit(X[chosen], np.sign(margin[chosen]), ridge)
            out[i] += np.arccos(np.clip(w @ teacher / np.linalg.norm(w), -1, 1)) / np.pi
    return out / trials
