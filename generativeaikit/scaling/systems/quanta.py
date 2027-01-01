"""The quantization model: smooth scaling laws as sums of sudden skills.

Michaud et al. (2023) suppose that what a model can learn comes in discrete *quanta*, each
learned or not, and learned in order of how often it is useful. If the ``k``-th quantum is
needed with probability proportional to ``k^(-1 - alpha)``, the mean loss is a power law
although every single skill appears at once: an explanation of how emergent abilities and
smooth losses live in the same model.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import FloatArray, QuantaRun

__all__ = ["learn_quanta", "quanta_loss"]


def _frequencies(alpha: float, n_quanta: int) -> FloatArray:
    """Zipf frequencies ``k^(-1 - alpha)`` of the quanta, normalized."""
    positive(alpha, "alpha")
    integer(n_quanta, "n_quanta", minimum=1)
    p = np.arange(1, n_quanta + 1, dtype=np.float64) ** (-1 - alpha)
    return np.asarray(p / p.sum())


def quanta_loss(
    learned: npt.ArrayLike, *, alpha: float = 1.0, n_quanta: int = 10_000
) -> FloatArray:
    """Loss of a model that has learned the most frequent quanta.

    The model fails on the examples that need a quantum it lacks, at a loss of 1 each. With
    one quantum per unit of capacity this is the scaling law in parameters, ``N^(-alpha)``.

    Parameters
    ----------
    learned : array_like
        Numbers of quanta learned, integers from 0 to ``n_quanta``.
    alpha : float
        The quanta have frequencies ``k^(-1 - alpha)``.
    n_quanta : int
        Number of quanta; keep it well above ``learned``, or the loss bends down.

    Returns
    -------
    numpy.ndarray
        Losses from 1 down to 0, the shape of ``learned``.

    Examples
    --------
    >>> loss = quanta_loss([10, 100], alpha=0.5, n_quanta=1_000_000)
    >>> round(float(np.log10(loss[0] / loss[1])), 2)
    0.49
    """
    n = np.asarray(learned, dtype=np.int64)
    p = _frequencies(alpha, n_quanta)
    if np.any((n < 0) | (n > n_quanta)):
        raise ValueError("learned must be between 0 and n_quanta")
    left = np.concatenate([np.cumsum(p[::-1])[::-1], [0.0]])
    return np.asarray(left[n])


def learn_quanta(
    samples: npt.ArrayLike,
    *,
    alpha: float = 1.0,
    n_quanta: int = 10_000,
    threshold: int = 5,
    trials: int = 20,
    seed: int = 0,
) -> QuantaRun:
    """Learn each quantum once the training data have shown it ``threshold`` times.

    Examples arrive as a Poisson process, so each quantum is met at its own rate and
    learned at one moment. The mean loss falls as ``D^(-alpha / (1 + alpha))``: slower than
    in parameters, because rare quanta take long to be seen.

    Parameters
    ----------
    samples : array_like
        ``(S,)`` positive training-set sizes ``D``.
    alpha : float
        The quanta have frequencies ``k^(-1 - alpha)``.
    n_quanta : int
        Number of quanta ``K``.
    threshold : int
        Examples needed to learn one quantum.
    trials : int
        Training runs averaged over.
    seed : int
        Seed of the arrival times.

    Returns
    -------
    QuantaRun
        The mean loss and the share of runs that have learned each quantum.

    References
    ----------
    Michaud, E. J., Liu, Z., Girit, U. and Tegmark, M. (2023). The quantization model of
    neural scaling. *NeurIPS*.

    Examples
    --------
    >>> run = learn_quanta([1e3, 1e5], trials=1)
    >>> np.unique(run.learned).tolist()
    [0.0, 1.0]
    >>> round(float(np.log10(run.loss[0] / run.loss[1]) / 2), 1)
    0.5
    """
    D = np.asarray(samples, dtype=np.float64).ravel()
    p = _frequencies(alpha, n_quanta)
    integer(threshold, "threshold", minimum=1)
    integer(trials, "trials", minimum=1)
    check_seed(seed)
    if not np.all(D > 0):
        raise ValueError("samples must be positive")
    rng = np.random.default_rng(seed)
    learned = np.zeros((D.size, n_quanta))
    for _ in range(trials):
        learned += rng.gamma(threshold, size=n_quanta) / p <= D[:, None]
    learned /= trials
    return QuantaRun(samples=D, frequency=p, learned=learned, loss=(1 - learned) @ p)
