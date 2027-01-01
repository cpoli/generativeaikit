"""Reward-model overoptimization measured against a known hidden reward.

Best-of-``n`` sampling has a closed-form KL from the base policy and an exact
expected value from ``N >= n`` samples, so its curve needs no extra noise; the fitted
functional forms are those of Gao, Schulman and Hilton (2022).
"""

from __future__ import annotations

from math import comb

import numpy as np
import numpy.typing as npt

from generativeaikit.alignment.core.base import BestOfNCurve, GoodhartFit

FloatArray = npt.NDArray[np.float64]

__all__ = ["best_of_n", "best_of_n_kl", "expected_max_weights", "fit_goodhart"]


def best_of_n_kl(n: npt.ArrayLike) -> FloatArray:
    """``KL(best-of-n || base) = log n - (n - 1) / n`` for a continuous proxy.

    Parameters
    ----------
    n
        Sample counts, at least 1, any shape.

    Returns
    -------
    numpy.ndarray
        The KL in nats, same shape as ``n``.

    Raises
    ------
    ValueError
        A count below 1.

    Examples
    --------
    >>> best_of_n_kl([1, 2]).round(6).tolist()
    [0.0, 0.193147]

    References
    ----------
    J. Hilton and L. Gao, "Measuring Goodhart's law", OpenAI blog, 2022; N. Stiennon et
    al., "Learning to summarize from human feedback", *NeurIPS*, 2020, app. G.3.
    """
    k = np.asarray(n, dtype=np.float64)
    if (k < 1).any():
        raise ValueError("n must be at least 1")
    out: FloatArray = np.log(k) - (k - 1) / k
    return out


def expected_max_weights(N: int, n: int) -> FloatArray:
    """Weights ``w_i = C(i, n - 1) / C(N, n)`` on the ``N`` samples sorted ascending.

    The best of a random ``n``-subset of ``N`` samples is the ``i``-th smallest with
    probability ``w_i``, so ``sum_i w_i x_(i)`` is the unbiased best-of-``n`` estimate.

    Parameters
    ----------
    N
        Number of samples available.
    n
        Number of samples the best is taken from.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` weights that sum to 1; the first ``n - 1`` are zero.

    Raises
    ------
    ValueError
        Not ``1 <= n <= N``.

    Examples
    --------
    >>> expected_max_weights(3, 2).tolist()
    [0.0, 0.3333333333333333, 0.6666666666666666]
    """
    if not 1 <= n <= N:
        raise ValueError(f"need 1 <= n <= N, not n={n!r}, N={N!r}")
    total = comb(N, n)
    return np.array([comb(i, n - 1) / total for i in range(N)])


def best_of_n(proxy: npt.ArrayLike, gold: npt.ArrayLike, ns: npt.ArrayLike) -> BestOfNCurve:
    """Expected proxy and hidden reward of the proxy's best of ``n``, for each ``n``.

    Parameters
    ----------
    proxy, gold
        ``(P, N)`` scores of ``N`` samples for each of ``P`` prompts.
    ns
        Sample counts, each at most ``N``.

    Returns
    -------
    generativeaikit.alignment.core.base.BestOfNCurve
        One value per entry of ``ns``, averaged over the prompts.

    Raises
    ------
    ValueError
        ``proxy`` and ``gold`` are not the same ``(P, N)`` shape, or a count is outside
        ``[1, N]``.
    """
    x = np.asarray(proxy, dtype=np.float64)
    g = np.asarray(gold, dtype=np.float64)
    if x.ndim != 2 or x.shape != g.shape:
        raise ValueError(f"need two (P, N) arrays of one shape, not {x.shape} and {g.shape}")
    n = np.asarray(ns, dtype=np.int64)
    order = np.argsort(x, axis=1, kind="stable")
    xs = np.take_along_axis(x, order, axis=1)
    gs = np.take_along_axis(g, order, axis=1)
    w = np.stack([expected_max_weights(x.shape[1], int(k)) for k in n])
    return BestOfNCurve(n, best_of_n_kl(n), (xs @ w.T).mean(axis=0), (gs @ w.T).mean(axis=0))


def fit_goodhart(kl: npt.ArrayLike, gain: npt.ArrayLike, form: str = "bon") -> GoodhartFit:
    r"""Least-squares fit of Gao et al.'s forms to the hidden-reward gain ``R(d) - R(0)``.

    .. math::

        R_{bon}(d) = d(\alpha - \beta d),\qquad R_{RL}(d) = d(\alpha - \beta\log d),
        \qquad d = \sqrt{KL}.

    Both are linear in ``(alpha, beta)``, so the fit is exact least squares.

    Parameters
    ----------
    kl
        ``(m,)`` KL divergences from the initial policy, in nats.
    gain
        ``(m,)`` hidden reward minus its value at the initial policy.
    form
        ``"bon"`` for best-of-``n`` or ``"rl"`` for reinforcement learning.

    Returns
    -------
    generativeaikit.alignment.core.base.GoodhartFit
        The coefficients and the residual of the fit.

    Raises
    ------
    ValueError
        An unknown ``form``, or mismatched inputs.

    Examples
    --------
    >>> kl = np.array([0.25, 1.0, 4.0])
    >>> fit = fit_goodhart(kl, np.sqrt(kl) * (1.0 - 0.5 * np.sqrt(kl)))
    >>> round(fit.alpha, 6), round(fit.beta, 6), round(fit.peak_kl, 6)
    (1.0, 0.5, 1.0)

    References
    ----------
    L. Gao, J. Schulman and J. Hilton, "Scaling laws for reward model overoptimization",
    *ICML*, 2023 (arXiv:2210.10760, 2022), eqs. 1-2.
    """
    if form not in ("bon", "rl"):
        raise ValueError(f'form must be "bon" or "rl", not {form!r}')
    k = np.asarray(kl, dtype=np.float64)
    y = np.asarray(gain, dtype=np.float64)
    if k.shape != y.shape or k.ndim != 1:
        raise ValueError(f"need two (m,) arrays, not {k.shape} and {y.shape}")
    d = np.sqrt(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        second = d * d if form == "bon" else np.where(d > 0, d * np.log(d), 0.0)
    A = np.stack([d, -second], axis=1)
    (alpha, beta), *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = GoodhartFit(form, float(alpha), float(beta), 0.0)
    rmse = float(np.sqrt(np.mean((fit.predict(k) - y) ** 2)))
    return GoodhartFit(form, float(alpha), float(beta), rmse)
