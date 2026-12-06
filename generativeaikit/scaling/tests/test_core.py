"""Result dataclasses and the optimizers in ``utils``: closed forms and invariants."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit.scaling import (
    ChinchillaBootstrap,
    ChinchillaFit,
    CortesFit,
    GrokkingRun,
    InferenceOptimal,
    KaplanFit,
    PowerLawFit,
    RepetitionFit,
    Sweep,
    TransferFit,
    golden_section,
    huber,
    least_squares,
)

CHINCHILLA = ChinchillaFit(1.69, 406.4, 410.7, 0.34, 0.28, 0.0)


def test_power_law_inverse_round_trips_and_is_inf_below_floor() -> None:
    fit = PowerLawFit(1.0, 4.0, 0.5, 0.0)
    x = np.array([1.0, 16.0, 400.0])
    assert np.allclose(fit.inverse(fit.predict(x)), x)
    assert np.all(np.isinf(fit.inverse([1.0, 0.5])))
    assert np.allclose(fit.predict(x) - fit.reducible(x), 1.0)


def test_kaplan_reduces_to_its_one_variable_limits() -> None:
    fit = KaplanFit(1e4, 1e6, 0.08, 0.1, 0.0)
    assert np.allclose(fit.predict(1e3, 1e30), fit.loss_vs_params(1e3), rtol=1e-6)
    assert np.allclose(fit.predict(1e30, 1e5), fit.loss_vs_data(1e5), rtol=1e-6)
    assert abs(float(fit.loss_vs_params(1e4)) - 1.0) < 1e-12


def test_chinchilla_optimum_matches_a_brute_force_search_on_the_isoflop_line() -> None:
    C = 1e21
    N, D = CHINCHILLA.optimal(C)
    assert abs(6 * float(N) * float(D) / C - 1) < 1e-10
    grid = np.geomspace(float(N) / 100, float(N) * 100, 200_001)
    best = grid[np.argmin(CHINCHILLA.predict(grid, C / (6 * grid)))]
    assert abs(best / float(N) - 1) < 1e-3
    assert abs(CHINCHILLA.a + CHINCHILLA.b - 1) < 1e-12
    assert np.allclose(CHINCHILLA.params, [1.69, 406.4, 410.7, 0.34, 0.28])


def test_bootstrap_values_and_intervals() -> None:
    samples = np.tile(CHINCHILLA.params, (11, 1))
    samples[:, 3] = np.linspace(0.3, 0.4, 11)
    boot = ChinchillaBootstrap(CHINCHILLA, samples)
    assert np.allclose(boot.values("a") + boot.values("b"), 1.0)
    assert np.allclose(boot.values("alpha"), samples[:, 3])
    lo, hi = boot.interval("alpha", 0.8)
    assert abs(lo - 0.31) < 1e-10 and abs(hi - 0.39) < 1e-10
    with pytest.raises(ValueError, match="unknown"):
        boot.values("gamma")
    with pytest.raises(ValueError, match="level"):
        boot.interval("E", 1.0)


def test_sweep_compute_counts_six_flops_per_parameter_token() -> None:
    s = Sweep(np.array([10.0, 20.0]), np.array([5.0, 5.0]), np.ones(2), np.ones(2), np.full(2, 4.0))
    assert len(s) == 2
    assert np.allclose(s.compute, [300.0, 600.0])
    assert np.allclose(s.compute_with_head, [420.0, 720.0])


def test_cortes_curves_meet_at_the_asymptote() -> None:
    fit = CortesFit(0.1, 2.0, 0.5, 1.0, 0.7)
    assert abs(float(fit.test(1e20)) - float(fit.train(1e20))) < 1e-6
    assert float(fit.train(10.0)) < 0.1 < float(fit.test(10.0))


def test_transfer_power_law() -> None:
    fit = TransferFit(2.0, 0.5, 0.25)
    assert abs(float(fit.predict(4.0, 16.0)) - 8.0) < 1e-12


@given(st.floats(0.1, 100.0), st.floats(1.0, 1e4))
@settings(max_examples=30, deadline=None)
def test_repetition_effective_tokens_bounds(R_star: float, epochs: float) -> None:
    fit = RepetitionFit(R_star, 0.0)
    U = 1000.0
    Dp = float(fit.effective_tokens(U, U * epochs))
    # one epoch counts fully; any number of epochs is worth at most U (1 + R*) and at
    # most the tokens actually seen
    assert U - 1e-9 <= Dp <= min(U * (1 + R_star), U * epochs) + 1e-6


def test_repetition_single_epoch_is_exact() -> None:
    assert abs(float(RepetitionFit(5.0, 0.0).effective_tokens(100.0, 100.0)) - 100.0) < 1e-12


def test_inference_optimal_total() -> None:
    r = InferenceOptimal(2.0, 10.0, 1.0, 2.0, 12.0, 20.0)
    assert r.total_flops == 32.0


def test_grokking_first_step() -> None:
    run = GrokkingRun(
        np.array([0, 10, 20]),
        np.array([0.5, 1.0, 1.0]),
        np.array([0.0, 0.2, 0.5]),
        *(np.zeros(3) for _ in range(3)),
    )
    assert run.first_step("train") == 10
    assert run.first_step("val") == -1
    assert run.first_step("val", 0.5) == 20


def test_huber_closed_form() -> None:
    r = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    assert np.allclose(huber(r, 1.0), [2.5, 0.125, 0.0, 0.125, 2.5])


def test_least_squares_solves_a_linear_problem_exactly() -> None:
    x = np.linspace(0, 1, 9)
    p, cost = least_squares(lambda p: p[0] * x**2 + p[1] - (3 * x**2 - 2), [0.0, 0.0])
    assert np.allclose(p, [3.0, -2.0]) and cost < 1e-20


def test_huber_least_squares_ignores_an_outlier() -> None:
    x = np.arange(10.0)
    y = 2 * x + 1
    y[3] += 100.0

    def r(p: np.ndarray) -> np.ndarray:
        return p[0] * x + p[1] - y

    plain, _ = least_squares(r, [0.0, 0.0])
    robust, _ = least_squares(r, [0.0, 0.0], delta=0.1, max_iter=500)
    assert abs(robust[0] - 2) < 0.02 and abs(robust[1] - 1) < 0.1
    assert abs(plain[1] - 1) > 5


def test_least_squares_stops_without_improvement_and_rejects_non_finite_steps() -> None:
    # at the optimum no step can improve; outside the domain the cost is inf
    p, cost = least_squares(lambda p: np.array([p[0] - 1.0]), [1.0])
    assert p.tolist() == [1.0] and cost == 0.0
    p, cost = least_squares(lambda p: np.log(p) - np.log(2.0), [1e-3])
    assert abs(p[0] - 2.0) < 1e-6
    _, cost = least_squares(lambda p: np.array([np.nan]), [0.0])
    assert cost == np.inf


def test_golden_section() -> None:
    assert abs(golden_section(lambda x: abs(x + 1.5), -4.0, 3.0) + 1.5) < 1e-8
    assert abs(golden_section(lambda x: -x, 0.0, 1.0) - 1.0) < 1e-8
    with pytest.raises(ValueError, match="lo < hi"):
        golden_section(lambda x: x, 1.0, 1.0)
