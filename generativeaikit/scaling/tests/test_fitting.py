"""Scaling-law fits recover the laws they were generated from."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.scaling import (
    ChinchillaFit,
    KaplanFit,
    Sweep,
    bootstrap_chinchilla,
    fit_chinchilla,
    fit_isoflop,
    fit_kaplan,
    fit_power_law,
)

TRUTH = ChinchillaFit(1.5, 40.0, 300.0, 0.4, 0.3, 0.0)


def _grid() -> tuple[np.ndarray, np.ndarray]:
    N, D = np.meshgrid(np.geomspace(1e3, 1e6, 5), np.geomspace(1e4, 1e8, 5))
    return N.ravel(), D.ravel()


def test_power_law_recovers_irreducible_loss() -> None:
    x = np.geomspace(1e3, 1e7, 12)
    fit = fit_power_law(x, 1.2 + 30.0 * x**-0.3)
    assert abs(fit.E - 1.2) < 1e-4 and abs(fit.alpha - 0.3) < 1e-4 and fit.rmse < 1e-6


def test_pure_power_law_is_a_log_log_line() -> None:
    x = np.geomspace(1.0, 1e4, 6)
    fit = fit_power_law(x, 5.0 * x**-0.25, irreducible=False)
    assert fit.E == 0.0 and abs(fit.A - 5) < 1e-10 and abs(fit.alpha - 0.25) < 1e-12


def test_power_law_input_checks() -> None:
    with pytest.raises(ValueError, match="positive"):
        fit_power_law([1.0, 2.0, 3.0], [1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="same length"):
        fit_power_law([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="at least"):
        fit_power_law([1.0, 2.0], [1.0, 2.0])


def test_kaplan_recovers_its_parameters() -> None:
    truth = KaplanFit(1e4, 1e5, 0.3, 0.2, 0.0)
    N, D = _grid()
    fit = fit_kaplan(N, D, truth.predict(N, D))
    assert abs(fit.alpha_N - 0.3) < 1e-3 and abs(fit.alpha_D - 0.2) < 1e-3
    assert abs(np.log(fit.N_c / 1e4)) < 0.01 and fit.rmse < 1e-6
    with pytest.raises(ValueError, match="same length"):
        fit_kaplan(N, D[:-1], N)


def test_chinchilla_approach_3_recovers_the_truth_and_its_optimum() -> None:
    N, D = _grid()
    fit = fit_chinchilla(N, D, TRUTH.predict(N, D))
    assert np.allclose(fit.params, TRUTH.params, rtol=1e-3)
    assert abs(fit.a - TRUTH.a) < 1e-3
    with pytest.raises(ValueError, match="delta"):
        fit_chinchilla(N, D, TRUTH.predict(N, D), delta=0.0)
    with pytest.raises(ValueError, match="same length"):
        fit_chinchilla(N, D, N[:-1])
    with pytest.raises(ValueError, match="same length"):
        fit_chinchilla(N, D[:-1], N)


def test_bootstrap_interval_covers_the_truth_under_noise() -> None:
    N, D = _grid()
    rng = np.random.default_rng(0)
    L = TRUTH.predict(N, D) * np.exp(0.01 * rng.normal(size=N.size))
    boot = bootstrap_chinchilla(N, D, L, n_boot=4, seed=1)
    assert boot.samples.shape == (4, 5)
    lo, hi = boot.interval("a", 0.99)
    assert lo - 0.05 < TRUTH.a < hi + 0.05


def test_isoflop_vertices_follow_the_analytic_optimum() -> None:
    C = np.repeat([1e12, 1e13, 1e14], 9)
    N = np.tile(np.geomspace(1e3, 1e7, 9), 3)
    D = C / (6 * N)
    sweep = Sweep(N, D, TRUTH.predict(N, D), C, np.full(N.size, 100.0))
    fit = fit_isoflop(sweep)
    assert abs(fit.a - TRUTH.a) < 0.05
    assert np.all(np.abs(np.log(fit.N_opt / TRUTH.optimal(fit.budgets)[0])) < 0.5)
    head = fit_isoflop(sweep, with_head=True)
    assert np.all(head.budgets > fit.budgets)


def test_isoflop_skips_sparse_and_concave_slices() -> None:
    C = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0])
    N = np.array([1.0, 2.0, 4.0] * 3 + [1.0])
    convex = (np.log(N) - 0.4 * C) ** 2
    L = np.where(C == 3.0, -convex, convex) + 1
    sweep = Sweep(N, C / (6 * N), L, C, 0 * N)
    fit = fit_isoflop(sweep)
    assert fit.budgets.size == 2
    with pytest.raises(ValueError, match="two budgets"):
        fit_isoflop(Sweep(N[:3], N[:3], L[:3], C[:3], 0 * N[:3]))
