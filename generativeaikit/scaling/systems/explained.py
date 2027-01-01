"""Why losses fall as power laws: the variance-limited and resolution-limited regimes.

Bahri et al. (2021) sort scaling laws by what holds the loss up. In the *resolution-limited*
regime a resource is too small to resolve the target's finer structure, and the exponent is
set by how fast the spectrum of the data decays. In the *variance-limited* regime the
resource is plentiful and its remaining effect is random fluctuation around the infinite
limit, which falls as the inverse of the resource whatever the data.

Both show in linear regression with a power-law spectrum: inputs have variance
``i^(-1 - alpha)`` along direction ``i``, the teacher is random, and the student sees the
input only through ``P`` random projections.
"""

from __future__ import annotations

import numpy as np

from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed

__all__ = ["spectral_regression_loss"]


def spectral_regression_loss(
    n_train: int,
    width: int | None,
    *,
    alpha: float = 1.0,
    dim: int = 1000,
    trials: int = 10,
    seed: int = 0,
) -> float:
    """Test loss of min-norm regression on ``width`` random projections of the input.

    The loss is averaged exactly over a unit Gaussian teacher, and by simulation over the
    training inputs and the projections. Calls that share ``seed``, ``n_train``, ``alpha``
    and ``dim`` share their training inputs, so the excess over ``width=None`` comes from
    the projections alone.

    Parameters
    ----------
    n_train : int
        Training points ``D``, without label noise.
    width : int or None
        Random projections ``P``; None for the infinitely wide student, which is ordinary
        min-norm regression on the input.
    alpha : float
        Decay of the spectrum ``i^(-1 - alpha)``, and the resolution-limited exponent.
    dim : int
        Input dimension; keep it well above ``n_train`` and ``width``, or the cut-off
        spectrum steepens the curve.
    trials : int
        Draws averaged over.
    seed : int
        Seed of the inputs and projections.

    Returns
    -------
    float
        Mean squared error on new inputs.

    References
    ----------
    Bahri, Y., Dyer, E., Kaplan, J., Lee, J. and Sharma, U. (2024). Explaining neural
    scaling laws. *PNAS* 121(27), e2311878121.

    Examples
    --------
    >>> narrow, wide = (spectral_regression_loss(32, p, dim=300) for p in (64, 128))
    >>> limit = spectral_regression_loss(32, None, dim=300)
    >>> narrow > wide > limit
    True
    """
    integer(n_train, "n_train", minimum=1)
    if width is not None:
        integer(width, "width", minimum=1)
    positive(alpha, "alpha")
    integer(dim, "dim", minimum=1)
    integer(trials, "trials", minimum=1)
    check_seed(seed)
    scale = np.arange(1, dim + 1, dtype=np.float64) ** (-(1 + alpha) / 2)
    inputs, projections = (np.random.default_rng([seed, k]) for k in (0, 1))
    total = 0.0
    for _ in range(trials):
        X = inputs.normal(size=(n_train, dim)) * scale
        if width is None:
            learned = np.linalg.pinv(X) @ X
        else:
            F = projections.normal(size=(dim, width)) / np.sqrt(width)
            learned = F @ (np.linalg.pinv(X @ F) @ X)
        total += float(np.sum(((np.eye(dim) - learned) * scale[:, None]) ** 2))
    return total / trials
