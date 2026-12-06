"""Learning curves, double descent and data-manifold scaling against closed forms."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.scaling import (
    ChinchillaFit,
    PowerLawFit,
    RepetitionFit,
    effective_data_transferred,
    fit_cortes,
    fit_repetition,
    fit_transfer,
    hebb_theory,
    inference_optimal,
    least_squares_curve,
    manifold_data,
    piecewise_linear_scaling,
    random_features_curve,
    teacher_student_curve,
    two_nn_dimension,
)


def test_hebb_theory_limits() -> None:
    # alpha -> 0 is chance; large alpha decays like sqrt(pi / (2 alpha)) / pi ... -> 0
    assert abs(float(hebb_theory(1e-12)) - 0.5) < 1e-6
    assert float(hebb_theory(1e6)) < 1e-3
    assert np.all(np.diff(hebb_theory(np.geomspace(0.1, 100, 20))) < 0)


def test_hebb_simulation_matches_theory() -> None:
    c = teacher_student_curve([0.5, 2.0, 8.0], n_inputs=40, trials=30, seed=3)
    assert c.theory is not None
    assert np.all(np.abs(c.test_error - c.theory) < 0.03)


def test_perceptron_beats_hebb_and_reaches_zero_training_error() -> None:
    hebb = teacher_student_curve([4.0], n_inputs=20, trials=10, seed=1)
    perc = teacher_student_curve([4.0], n_inputs=20, trials=10, rule="perceptron", seed=1)
    assert perc.theory is None
    assert perc.test_error[0] < hebb.test_error[0]
    # separable data: the perceptron converges to zero training error (Novikoff 1962)
    assert perc.train_error[0] == 0.0
    # one epoch is not enough to separate
    short = teacher_student_curve([4.0], n_inputs=20, trials=3, rule="perceptron", epochs=1)
    assert short.train_error[0] > 0


def test_teacher_student_input_checks() -> None:
    with pytest.raises(ValueError, match="rule"):
        teacher_student_curve([1.0], rule="adaline")
    with pytest.raises(ValueError, match="positive"):
        teacher_student_curve([0.0])


def test_least_squares_curve_matches_the_wishart_mean() -> None:
    c = least_squares_curve([15, 40], dim=4, noise=0.5, trials=300, seed=2)
    assert c.theory is not None
    assert np.all(np.abs(c.test_error / c.theory - 1) < 0.1)
    # training error is biased low by exactly sigma^2 (1 - d / n) in expectation
    assert np.all(np.abs(c.train_error / (0.25 * (1 - 4 / c.sizes)) - 1) < 0.1)
    with pytest.raises(ValueError, match="exceed"):
        least_squares_curve([5], dim=4)


def test_cortes_fit_recovers_both_curves_and_checks_inputs() -> None:
    n = np.array([20.0, 40, 80, 160, 320])
    fit = fit_cortes(n, 0.2 - 0.5 * n**-0.6, 0.2 + 2 * n**-0.4)
    assert abs(fit.asymptote - 0.2) < 1e-5 and abs(fit.b - 2) < 1e-3
    with pytest.raises(ValueError, match="same length"):
        fit_cortes(n, n[:-1], n)
    with pytest.raises(ValueError, match="at least 3"):
        fit_cortes(n[:2], n[:2], n[:2])


def test_double_descent_peaks_at_interpolation() -> None:
    p = np.array([10, 40, 400])
    c = random_features_curve(p, n_train=40, trials=10, seed=0)
    assert c.n_train == 40
    # p >= n interpolates; the test error peaks at p = n and falls again past it
    assert np.all(c.train_error[1:] < 1e-12)
    assert c.test_error[1] > 3 * c.test_error[0] and c.test_error[1] > 3 * c.test_error[2]
    with pytest.raises(ValueError, match="noise"):
        random_features_curve([10], noise=-1.0)
    with pytest.raises(ValueError, match="features"):
        random_features_curve([0])


def test_two_nn_recovers_intrinsic_dimension_of_the_embedded_sheet() -> None:
    _, x, _ = manifold_data(1500, 3, ambient=16, seed=0)
    assert x.shape == (1500, 16)
    assert abs(two_nn_dimension(x) - 3) < 0.4
    with pytest.raises(ValueError, match="n >= 3"):
        two_nn_dimension(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="duplicate"):
        two_nn_dimension(np.zeros((5, 2)))


def test_piecewise_linear_exponent_is_four_over_d() -> None:
    # second-order error ~ h^4 with h ~ K^(-1/d): loss ~ N^(-4/d) (Sharma and Kaplan 2020)
    s = piecewise_linear_scaling(2, [16, 64, 256], n_train=6000, n_test=500)
    assert s.dimension == 2 and abs(s.fit.alpha - 2.0) < 0.4
    with pytest.raises(ValueError, match="two cell counts"):
        piecewise_linear_scaling(1, [4])


def test_repetition_fit_recovers_R_star_and_checks_inputs() -> None:
    fresh = PowerLawFit(1.0, 10.0, 0.3, 0.0)
    U, D = np.full(5, 1e3), np.geomspace(2e3, 1e5, 5)
    fit = fit_repetition(U, D, fresh.predict(RepetitionFit(15.0, 0).effective_tokens(U, D)), fresh)
    assert abs(fit.R_star - 15) < 1e-3 and fit.rmse < 1e-8
    with pytest.raises(ValueError, match="same length"):
        fit_repetition(U, D[:-1], D, fresh)
    with pytest.raises(ValueError, match="unique <= tokens"):
        fit_repetition(D, U, U, fresh)


def test_inference_optimal_shrinks_the_model_as_demand_grows() -> None:
    fit = ChinchillaFit(1.69, 406.4, 410.7, 0.34, 0.28, 0.0)
    runs = [inference_optimal(fit, 2.3, d) for d in (0.0, 1e11, 1e13)]
    assert runs[0].N > runs[1].N > runs[2].N
    for r in runs:
        assert abs(float(fit.predict(r.N, r.D)) - 2.3) < 1e-9
    with pytest.raises(ValueError, match="exceed"):
        inference_optimal(fit, 1.0, 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        inference_optimal(fit, 2.3, -1.0)


def test_transfer_round_trip() -> None:
    scratch = PowerLawFit(0.5, 20.0, 0.4, 0.0)
    D_F, N = np.meshgrid([1e2, 1e3, 1e4], [1e3, 1e4])
    D_T = 3.0 * D_F**0.3 * N**0.5
    D_T_hat = effective_data_transferred(D_F, scratch.predict(D_F + D_T), scratch)
    assert np.allclose(D_T_hat, D_T, rtol=1e-8)
    fit = fit_transfer(D_F, N, D_T_hat)
    assert np.allclose([fit.coefficient, fit.alpha, fit.beta], [3.0, 0.3, 0.5], rtol=1e-6)
    assert np.isinf(effective_data_transferred([1.0], [0.4], scratch)[0])
    with pytest.raises(ValueError, match="at least 3"):
        fit_transfer([1.0], [1.0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        fit_transfer([1.0, 2.0, np.inf], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="D_T"):
        fit_transfer([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0])
