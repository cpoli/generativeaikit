"""One error landscape over model size and data, fitted to small runs and extrapolated.

Rosenfeld et al. (2019) fit the error of a model family as a function of its size ``m`` and
its training data ``n``: a sum of two power laws and a constant where the model has learned
something, and the error of random guessing where it has not, joined by a smooth envelope.
Fitted on small models and little data, it predicts the error of runs many times larger.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import positive
from generativeaikit.scaling.core.base import ConstructiveFit, FloatArray
from generativeaikit.scaling.systems.fitting import _positive, _rmse
from generativeaikit.scaling.utils.optimize import least_squares

__all__ = ["fit_constructive"]


def fit_constructive(
    m: npt.ArrayLike, n: npt.ArrayLike, error: npt.ArrayLike, *, e0: float
) -> ConstructiveFit:
    """Fit Rosenfeld et al.'s landscape to the errors of a set of runs.

    Least squares on ``log error`` from a grid of starting exponents and constants.

    Parameters
    ----------
    m : array_like
        ``(R,)`` model sizes, for example parameter counts.
    n : array_like
        ``(R,)`` data sizes, for example training tokens.
    error : array_like
        ``(R,)`` errors or losses, at least six.
    e0 : float
        Error of random guessing; ``log V`` for a loss in nats over ``V`` tokens.

    Returns
    -------
    ConstructiveFit
        The fitted landscape.

    References
    ----------
    Rosenfeld, J. S., Rosenfeld, A., Belinkov, Y. and Shavit, N. (2020). A constructive
    prediction of the generalization error across scales. *ICLR*.

    Examples
    --------
    >>> true = ConstructiveFit(e0=4.0, alpha=0.5, beta=0.4, b=0.5, c=0.01, eta=0.1, rmse=0.0)
    >>> m, n = (g.ravel() for g in np.meshgrid([1e2, 1e3, 1e4], [1e3, 1e4, 1e5]))
    >>> fit = fit_constructive(m, n, true.predict(m, n), e0=4.0)
    >>> bool(np.isclose(fit.predict(1e6, 1e7), true.predict(1e6, 1e7), rtol=1e-3))
    True
    """
    M, D, y = _positive(m, "m"), _positive(n, "n"), _positive(error, "error")
    if not M.shape == D.shape == y.shape or y.size < 6:
        raise ValueError("m, n and error must be equally long, with at least 6 runs")
    positive(e0, "e0")
    lm, ln, ly = np.log(M), np.log(D), np.log(y)
    m0, n0 = lm.mean(), ln.mean()

    def residual(p: FloatArray) -> FloatArray:
        # The fit sets eta = 1 and scales the terms; the result divides by the data term.
        q = np.clip(p, -30, 30)
        u = np.exp(q[0] - q[3] * (ln - n0)) + np.exp(q[1] - q[4] * (lm - m0)) + np.exp(q[2])
        return np.asarray(np.log(e0) + np.log(u) - 0.5 * np.log1p(u * u) - ly)

    best, cost = np.zeros(5), np.inf
    for alpha in (0.1, 0.3, 0.6):
        for beta in (0.1, 0.3, 0.6):
            for c in (-3.0, -1.0):
                p, value = least_squares(residual, [-1.0, -1.0, c, alpha, beta])
                if value < cost:
                    best, cost = np.clip(p, -30, 30), value
    log_a = best[0] + best[3] * n0
    return ConstructiveFit(
        e0=float(e0),
        alpha=float(best[3]),
        beta=float(best[4]),
        b=float(np.exp(best[1] + best[4] * m0 - log_a)),
        c=float(np.exp(best[2] - log_a)),
        eta=float(np.exp(-log_a)),
        rmse=_rmse(residual(best)),
    )
