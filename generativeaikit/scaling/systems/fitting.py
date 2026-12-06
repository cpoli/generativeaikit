"""Fitting scaling laws: power laws, Kaplan's ``L(N, D)`` and Chinchilla's three approaches.

Every fit works on ``log L``, which weights a 1% miss the same at every scale, and runs
:func:`~generativeaikit.scaling.least_squares` from a small grid of starts so a bad basin cannot
trap it.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit._validation import integer
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import (
    ChinchillaBootstrap,
    ChinchillaFit,
    FloatArray,
    IsoFlopFit,
    KaplanFit,
    PowerLawFit,
    Sweep,
)
from generativeaikit.scaling.utils.optimize import least_squares

__all__ = [
    "bootstrap_chinchilla",
    "fit_chinchilla",
    "fit_isoflop",
    "fit_kaplan",
    "fit_power_law",
]


def _positive(values: npt.ArrayLike, name: str) -> FloatArray:
    out = np.asarray(values, dtype=np.float64).ravel()
    if not np.all(np.isfinite(out)) or np.any(out <= 0):
        raise ValueError(f"{name} must be finite and positive")
    return out


def _pair(x: npt.ArrayLike, y: npt.ArrayLike, minimum: int) -> tuple[FloatArray, FloatArray]:
    x, y = _positive(x, "x"), _positive(y, "loss")
    if x.shape != y.shape:
        raise ValueError("x and loss must have the same length")
    if x.size < minimum:
        raise ValueError(f"need at least {minimum} points")
    return x, y


def _rmse(r: FloatArray) -> float:
    return float(np.sqrt(np.mean(r**2)))


def fit_power_law(
    x: npt.ArrayLike, loss: npt.ArrayLike, *, irreducible: bool = True
) -> PowerLawFit:
    """Fit ``L = E + A x^(-alpha)`` to positive ``(x, loss)`` pairs.

    With ``irreducible=False``, ``E = 0`` and the fit is the straight line through
    ``(log x, log L)``. Otherwise ``E`` is scanned over ``[0, min L)``, a line is fitted
    to ``log(L - E)`` for each value, and the best start is refined by
    Levenberg-Marquardt on ``log L`` with ``E = exp(e)`` kept positive.

    Parameters
    ----------
    x
        Positive scale variable: parameters, tokens or compute.
    loss
        Positive losses.
    irreducible
        Whether to fit the irreducible loss ``E``.

    Returns
    -------
    PowerLawFit
        The fit.

    References
    ----------
    Hestness, J. et al. (2017). Deep learning scaling is predictable, empirically.
    arXiv:1712.00409.

    Examples
    --------
    >>> x = np.array([1.0, 10.0, 100.0, 1000.0])
    >>> fit = fit_power_law(x, 0.5 + 3.0 * x**-0.4)
    >>> round(fit.E, 6), round(fit.A, 6), round(fit.alpha, 6)
    (0.5, 3.0, 0.4)
    """
    x, y = _pair(x, loss, 3 if irreducible else 2)
    lx, ly = np.log(x), np.log(y)

    def line(target: FloatArray) -> tuple[float, float]:
        slope, intercept = np.polyfit(lx, target, 1)
        return float(intercept), float(-slope)

    if not irreducible:
        a, alpha = line(ly)
        return PowerLawFit(0.0, float(np.exp(a)), alpha, _rmse(a - alpha * lx - ly))

    def residual(p: FloatArray) -> FloatArray:
        return np.asarray(np.logaddexp(p[0], p[1] - p[2] * lx) - ly)

    best: tuple[float, FloatArray] | None = None
    for frac in np.linspace(0.0, 0.99, 34)[1:]:
        E = frac * float(np.min(y))
        a, alpha = line(np.log(y - E))
        p, cost = least_squares(residual, [np.log(E), a, alpha])
        if best is None or cost < best[0]:
            best = (cost, p)
    assert best is not None
    p = best[1]
    return PowerLawFit(float(np.exp(p[0])), float(np.exp(p[1])), float(p[2]), _rmse(residual(p)))


def fit_kaplan(N: npt.ArrayLike, D: npt.ArrayLike, loss: npt.ArrayLike) -> KaplanFit:
    """Fit Kaplan et al.'s ``L(N, D) = [(N_c / N)^(alpha_N / alpha_D) + D_c / D]^alpha_D``.

    The fit runs on ``log L = alpha_D log((N_c / N)^(alpha_N / alpha_D) + D_c / D)``,
    from a grid of exponents with the scales started at the data's geometric means.

    Parameters
    ----------
    N, D, loss
        Positive arrays of the same length (at least 4).

    Returns
    -------
    KaplanFit
        The fit.

    References
    ----------
    Kaplan, J. et al. (2020). Scaling laws for neural language models. arXiv:2001.08361,
    eq. 1.5.

    Examples
    --------
    >>> N, D = np.meshgrid([1e3, 1e4, 1e5], [1e5, 1e6, 1e7])
    >>> truth = KaplanFit(1e8, 1e9, 0.08, 0.1, 0.0)
    >>> fit = fit_kaplan(N.ravel(), D.ravel(), truth.predict(N, D).ravel())
    >>> round(fit.alpha_N, 4), round(fit.alpha_D, 4)
    (0.08, 0.1)
    """
    N, y = _pair(N, loss, 4)
    D = _positive(D, "D")
    if D.shape != N.shape:
        raise ValueError("N, D and loss must have the same length")
    lN, lD, ly = np.log(N), np.log(D), np.log(y)

    def residual(p: FloatArray) -> FloatArray:
        lnc, ldc, aN, aD = p
        inner = np.logaddexp((aN / aD) * (lnc - lN), ldc - lD)
        return np.asarray(aD * inner - ly)

    best: tuple[float, FloatArray] | None = None
    for aN in (0.05, 0.2, 0.5):
        for aD in (0.05, 0.2, 0.5):
            for shift in (0.0, 5.0, 10.0):
                p0 = [lN.mean() + shift / aN, lD.mean() + shift / aD, aN, aD]
                p, cost = least_squares(residual, p0)
                if best is None or cost < best[0]:
                    best = (cost, p)
    assert best is not None
    p = best[1]
    return KaplanFit(
        float(np.exp(p[0])), float(np.exp(p[1])), float(p[2]), float(p[3]), _rmse(residual(p))
    )


_GRID = [
    (e, a, b, alpha, beta)
    for e in (-1.0, 0.5)
    for a in (0.0, 5.0, 10.0)
    for b in (0.0, 5.0, 10.0)
    for alpha in (0.2, 0.5, 1.0)
    for beta in (0.2, 0.5, 1.0)
]


def _chinchilla(
    lN: FloatArray, lD: FloatArray, ly: FloatArray, delta: float, starts: list[FloatArray]
) -> tuple[FloatArray, float]:
    def residual(p: FloatArray) -> FloatArray:
        e, a, b, alpha, beta = p
        terms = np.stack([np.full_like(lN, e), a - alpha * lN, b - beta * lD])
        return np.asarray(np.logaddexp(np.logaddexp(terms[0], terms[1]), terms[2]) - ly)

    best: tuple[float, FloatArray] | None = None
    for p0 in starts:
        p, cost = least_squares(residual, p0, delta=delta, max_iter=100)
        if best is None or cost < best[0]:
            best = (cost, p)
    assert best is not None
    return best[1], best[0]


def _to_fit(p: FloatArray, cost: float) -> ChinchillaFit:
    e, a, b, alpha, beta = (float(v) for v in p)
    return ChinchillaFit(float(np.exp(e)), float(np.exp(a)), float(np.exp(b)), alpha, beta, cost)


def _triple(
    N: npt.ArrayLike, D: npt.ArrayLike, loss: npt.ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    N, y = _pair(N, loss, 5)
    D = _positive(D, "D")
    if D.shape != N.shape:
        raise ValueError("N, D and loss must have the same length")
    return np.log(N), np.log(D), np.log(y)


def fit_chinchilla(
    N: npt.ArrayLike, D: npt.ArrayLike, loss: npt.ArrayLike, *, delta: float = 1e-3
) -> ChinchillaFit:
    """Chinchilla's approach 3: fit ``L(N, D) = E + A / N^alpha + B / D^beta``.

    Following Hoffmann et al., the parameters are ``E = exp(e)``, ``A = exp(a)`` and
    ``B = exp(b)``, the prediction is ``LSE(a - alpha log N, b - beta log D, e)``, and the
    Huber loss (``delta = 1e-3``) of its gap to ``log L`` is minimized from a grid of
    starts. The Huber loss keeps a few undertrained runs from dragging the fit.

    Parameters
    ----------
    N, D, loss
        Positive arrays of the same length (at least 5).
    delta
        Huber threshold on log residuals.

    Returns
    -------
    ChinchillaFit
        The fit; its :meth:`~ChinchillaFit.optimal` gives ``N_opt(C)`` and ``D_opt(C)``.

    References
    ----------
    Hoffmann, J. et al. (2022). Training compute-optimal large language models.
    NeurIPS 35, section 3.3. arXiv:2203.15556.

    Examples
    --------
    >>> N, D = np.meshgrid(np.geomspace(1e3, 1e5, 5), np.geomspace(1e5, 1e7, 5))
    >>> truth = ChinchillaFit(1.5, 40.0, 300.0, 0.35, 0.3, 0.0)
    >>> fit = fit_chinchilla(N.ravel(), D.ravel(), truth.predict(N, D).ravel())
    >>> np.allclose(fit.params, truth.params, rtol=1e-4)
    True
    """
    if not delta > 0:
        raise ValueError("delta must be positive")
    lN, lD, ly = _triple(N, D, loss)
    p, cost = _chinchilla(lN, lD, ly, delta, [np.array(g) for g in _GRID])
    return _to_fit(p, cost)


def bootstrap_chinchilla(
    N: npt.ArrayLike,
    D: npt.ArrayLike,
    loss: npt.ArrayLike,
    *,
    n_boot: int = 100,
    delta: float = 1e-3,
    seed: int = 0,
) -> ChinchillaBootstrap:
    """Refit :func:`fit_chinchilla` on ``n_boot`` resamples of the runs, with replacement.

    Each refit starts from the full-data fit, as Hoffmann et al. do, so the spread
    measures the data's uncertainty rather than the optimizer's.

    Parameters
    ----------
    N, D, loss
        The runs.
    n_boot
        Number of resamples.
    delta
        Huber threshold.
    seed
        Seed of the resampling.

    Returns
    -------
    ChinchillaBootstrap
        The full fit and the resampled parameters; ``interval("a")`` is the confidence
        interval of the compute-optimal exponent.

    Examples
    --------
    >>> N, D = np.meshgrid(np.geomspace(1e3, 1e5, 4), np.geomspace(1e5, 1e7, 4))
    >>> truth = ChinchillaFit(1.5, 40.0, 300.0, 0.35, 0.3, 0.0)
    >>> noise = np.exp(np.random.default_rng(0).normal(0, 0.01, N.shape))
    >>> boot = bootstrap_chinchilla(N, D, truth.predict(N, D) * noise, n_boot=10)
    >>> lo, hi = boot.interval("a")
    >>> lo < hi
    True
    """
    integer(n_boot, "n_boot", minimum=1)
    check_seed(seed)
    fit = fit_chinchilla(N, D, loss, delta=delta)
    lN, lD, ly = _triple(N, D, loss)
    start = np.array([np.log(fit.E), np.log(fit.A), np.log(fit.B), fit.alpha, fit.beta])
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, lN.size, lN.size)
        p, _ = _chinchilla(lN[idx], lD[idx], ly[idx], delta, [start])
        f = _to_fit(p, 0.0)
        rows.append(f.params)
    return ChinchillaBootstrap(fit, np.array(rows))


def fit_isoflop(sweep: Sweep, *, with_head: bool = False, min_runs: int = 3) -> IsoFlopFit:
    """Chinchilla's approach 2: per budget, fit a parabola to loss against ``log N``.

    Runs sharing a planned budget form an isoFLOP slice; the parabola's vertex is that
    budget's ``N_opt``, and a log-log line through the vertices gives ``N_opt ∝ C^a``.

    Parameters
    ----------
    sweep
        The runs; slices are grouped by :attr:`~generativeaikit.scaling.core.base.Sweep.budget`.
    with_head
        Count the output projection in ``N`` (and in ``C``), as Porian et al. (2024) do,
        instead of Kaplan's non-embedding count.
    min_runs
        Budgets with fewer runs are skipped.

    Returns
    -------
    IsoFlopFit
        The vertices and the exponent.

    References
    ----------
    Hoffmann, J. et al. (2022). Training compute-optimal large language models.
    NeurIPS 35, section 3.2.

    Examples
    --------
    >>> truth = ChinchillaFit(1.5, 40.0, 300.0, 0.4, 0.4, 0.0)
    >>> C = np.repeat([1e12, 1e13, 1e14], 7)
    >>> N = np.tile(np.geomspace(1e4, 1e6, 7), 3)
    >>> sweep = Sweep(N, C / (6 * N), truth.predict(N, C / (6 * N)), C, 0 * N)
    >>> abs(fit_isoflop(sweep).a - 0.5) < 0.05
    True
    """
    integer(min_runs, "min_runs", minimum=3)
    N = sweep.params + sweep.head_params if with_head else sweep.params
    C_all = sweep.compute_with_head if with_head else sweep.compute
    budgets, vertices, losses, coefs = [], [], [], []
    for b in np.unique(sweep.budget):
        sel = sweep.budget == b
        if sel.sum() < min_runs:
            continue
        lN = np.log(N[sel])
        c = np.polyfit(lN, sweep.loss[sel], 2)
        if c[0] <= 0:
            continue
        v = -c[1] / (2 * c[0])
        budgets.append(float(np.exp(np.mean(np.log(C_all[sel])))))
        vertices.append(float(np.exp(v)))
        losses.append(float(np.polyval(c, v)))
        coefs.append(c)
    if len(budgets) < 2:
        raise ValueError("need at least two budgets with a convex slice")
    slope = float(np.polyfit(np.log(budgets), np.log(vertices), 1)[0])
    return IsoFlopFit(
        np.array(budgets), np.array(vertices), np.array(losses), slope, np.array(coefs)
    )
