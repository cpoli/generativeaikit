"""Tests of the results added to the history page: why scaling laws arise, and where they bend."""

import numpy as np
import pytest

import generativeaikit
from generativeaikit import neural as nn

sc = generativeaikit.scaling
RTOL = 1e-6


def test_infinite_width_is_the_limit_of_wide_students():
    limit = sc.spectral_regression_loss(16, None, dim=100, trials=5)
    wide = sc.spectral_regression_loss(16, 20_000, dim=100, trials=5)
    narrow = sc.spectral_regression_loss(16, 32, dim=100, trials=5)
    assert np.isclose(wide, limit, rtol=0.05)
    assert narrow > 1.5 * limit


def test_epoch_wise_curve_starts_at_the_null_model_and_fits_its_training_set():
    curve = sc.epoch_wise_curve([0.0, 1.0, 1e3, 1e6], n_train=20, dim=10, trials=5)
    assert np.all(np.diff(curve.train_error) <= 1e-12)
    assert np.all(curve.test_error > 0)
    with pytest.raises(ValueError, match="times"):
        sc.epoch_wise_curve([-1.0])
    with pytest.raises(ValueError, match="noise"):
        sc.epoch_wise_curve([1.0], noise=-1.0)


def test_fit_constructive_recovers_its_own_predictions():
    true = sc.ConstructiveFit(e0=4.0, alpha=0.4, beta=0.3, b=2.0, c=0.02, eta=0.1, rmse=0.0)
    m, n = (g.ravel() for g in np.meshgrid(np.geomspace(1e2, 1e6, 6), np.geomspace(1e3, 1e7, 6)))
    fit = sc.fit_constructive(m, n, true.predict(m, n), e0=4.0)
    assert fit.rmse < 1e-3
    assert np.allclose(fit.predict(m, n), true.predict(m, n), rtol=5e-3)
    with pytest.raises(ValueError, match="at least 6"):
        sc.fit_constructive(m[:5], n[:5], np.ones(5), e0=4.0)


def test_pruning_helps_with_much_data_and_hurts_with_little():
    random, hard = (sc.pruned_perceptron_error([1, 8], f, dim=30, trials=10) for f in (1.0, 0.2))
    assert hard[0] > random[0]
    assert hard[1] < random[1]
    easy = sc.pruned_perceptron_error([8], 0.2, keep="easy", dim=30, trials=10)
    assert easy[0] > hard[1]


@pytest.mark.parametrize(
    ("kept", "fraction", "keep", "match"),
    [
        ([1.0], 0.0, "hard", "keep_fraction"),
        ([1.0], 0.5, "best", "keep must"),
        ([0.001], 0.5, "hard", "at least one"),
    ],
)
def test_pruning_rejects_bad_arguments(kept, fraction, keep, match):
    with pytest.raises(ValueError, match=match):
        sc.pruned_perceptron_error(kept, fraction, keep=keep)


def test_pruning_without_regularization_stops_after_its_last_newton_step():
    error = sc.pruned_perceptron_error([1], 1.0, dim=3, trials=2, ridge=1e-14)
    assert 0 <= error[0] <= 1


def test_quanta_loss_is_the_unlearned_frequency():
    loss = sc.quanta_loss([0, 1, 3], alpha=1.0, n_quanta=3)
    p = np.array([1, 1 / 4, 1 / 9]) / (1 + 1 / 4 + 1 / 9)
    assert np.allclose(loss, [1.0, p[1] + p[2], 0.0], rtol=RTOL, atol=1e-12)
    with pytest.raises(ValueError, match="learned"):
        sc.quanta_loss([4], n_quanta=3)


def test_quanta_are_learned_in_steps():
    run = sc.learn_quanta([10, 1000, 100_000], n_quanta=50, trials=1)
    assert set(np.unique(run.learned)) <= {0.0, 1.0}
    assert np.all(np.diff(run.loss) <= 0)
    assert np.allclose(run.loss, 1 - run.learned @ run.frequency, rtol=RTOL, atol=1e-12)
    with pytest.raises(ValueError, match="samples"):
        sc.learn_quanta([0])


def test_gradient_noise_scale_matches_its_definition():
    rng = np.random.default_rng(0)
    gradients = 0.5 + rng.normal(size=(200_000, 4))
    assert np.isclose(sc.gradient_noise_scale(gradients), 4.0, rtol=0.05)
    with pytest.raises(ValueError, match="gradients"):
        sc.gradient_noise_scale(np.ones(3))


def test_fit_critical_batch_recovers_the_law():
    batch = np.array([1, 4, 16, 64, 256])
    fit = sc.fit_critical_batch(batch, 10 * (1 + 40 / batch))
    assert np.isclose(fit.min_steps, 10, rtol=RTOL)
    assert np.isclose(fit.critical_batch, 40, rtol=RTOL)
    assert np.isclose(fit.min_examples, 400, rtol=RTOL)
    assert np.allclose(fit.examples(batch), batch * fit.steps(batch), rtol=RTOL)
    with pytest.raises(ValueError, match="fall"):
        sc.fit_critical_batch(batch, batch)


def test_larger_batches_need_fewer_steps():
    steps = sc.sgd_steps_to_target([2, 16, 512], dim=10, trials=5)
    assert np.all(np.diff(steps) < 0)


@pytest.mark.parametrize(
    ("batch", "options", "match"),
    [
        ([0], {}, "batch"),
        ([1], {"noise": -1.0}, "noise"),
        ([1], {"start": 1.0}, "start"),
        ([1], {"max_lr": 2.0}, "max_lr"),
    ],
)
def test_sgd_steps_rejects_bad_arguments(batch, options, match):
    with pytest.raises(ValueError, match=match):
        sc.sgd_steps_to_target(batch, **options)


def test_fit_routed_recovers_the_law():
    true = sc.RoutedFit(a=-0.1, b=-0.2, c=0.02, d=1.0, E_start=1.5, E_max=100.0, rmse=0.0)
    N, E = (g.ravel() for g in np.meshgrid(np.geomspace(1e2, 1e6, 5), [1, 2, 4, 8, 32, 128]))
    fit = sc.fit_routed(N, E, true.predict(N, E))
    assert fit.rmse < 1e-3
    assert np.allclose(fit.predict(N, E), true.predict(N, E), rtol=5e-3)


def test_effective_parameters_match_a_dense_model():
    fit = sc.RoutedFit(a=-0.1, b=-0.2, c=0.02, d=1.0, E_start=1.5, E_max=100.0, rmse=0.0)
    assert np.isclose(fit.cutoff, 1e10, rtol=RTOL)
    dense = fit.effective_parameters(1e4, 16)
    assert dense > 1e4
    assert np.isclose(fit.predict(dense, 1), fit.predict(1e4, 16), rtol=RTOL)
    never = sc.RoutedFit(a=-0.1, b=-0.2, c=0.0, d=1.0, E_start=1.5, E_max=100.0, rmse=0.0)
    assert np.isinf(never.cutoff)


def test_routing_helps_until_the_noise_floor():
    loss = sc.routed_regression_loss([4, 32], [1, 8], n_train=1000, n_test=500, trials=2)
    assert loss.shape == (2, 2)
    assert loss[0, 1] < loss[0, 0]
    assert np.all(loss > 0.2)
    # Few training points and many experts leave some experts without any data.
    assert np.all(np.isfinite(sc.routed_regression_loss([2], [20], n_train=5, n_test=50, trials=2)))


def test_routed_models_reject_bad_arguments():
    with pytest.raises(ValueError, match="at least 1"):
        sc.routed_regression_loss([0], [1])
    with pytest.raises(ValueError, match="noise"):
        sc.routed_regression_loss([1], [1], noise=-1.0)
    with pytest.raises(ValueError, match="at least 8"):
        sc.fit_routed([1, 2], [1, 2], [1, 2])
    with pytest.raises(ValueError, match="three of E"):
        sc.fit_routed([1, 2] * 4, [1, 1, 2, 2] * 2, np.ones(8))


def test_broken_power_law_changes_exponent_at_its_break():
    true = sc.BrokenPowerLaw(
        a=0.0, b=5.0, c0=0.5, c=np.array([-0.3]), d=np.array([100.0]), f=np.array([0.3]), rmse=0.0
    )
    x = np.geomspace(1, 1e4, 30)
    y = true.predict(x)
    straight, broken = (sc.fit_broken_power_law(x, y, breaks=k, starts=5) for k in (0, 1))
    assert broken.rmse < 1e-3 < straight.rmse
    assert np.allclose(broken.exponents, true.exponents, rtol=0.05)
    assert np.allclose(true.exponents, [-0.5, -0.2], rtol=RTOL)
    with pytest.raises(ValueError, match="limit"):
        sc.fit_broken_power_law(x, y, limit=100.0)


def test_quantize_model_rounds_matrices_and_leaves_the_original():
    model = nn.TinyGPT(8, 8, 2, 1, 16, seed=0)
    before = [p.data.copy() for p in model.parameters()]
    rounded = sc.quantize_model(model, 2)
    for p, q, old in zip(model.parameters(), rounded.parameters(), before, strict=True):
        assert np.allclose(p.data, old, rtol=RTOL)
        if q.data.ndim != 2:
            assert np.allclose(q.data, old, rtol=RTOL)


def test_precision_table_shows_overtraining():
    table = sc.checkpoint_table("precision")
    assert table["degradation"].shape == (table["params"].size, table["bits"].size)
    for size in np.unique(table["params"]):
        rows = table["params"] == size
        rounded = table["loss"][rows] + table["degradation"][rows, 0]
        assert np.argmin(rounded) < rounded.size - 1


def test_fit_precision_rejects_bad_arguments():
    with pytest.raises(ValueError, match="at least 5"):
        sc.fit_precision([1], [1], [1], [1])
    with pytest.raises(ValueError, match="vary"):
        sc.fit_precision(np.ones(6), np.arange(1, 7), np.arange(1, 7), np.ones(6))


def test_fit_precision_recovers_its_own_predictions():
    true = sc.PrecisionFit(C=0.1, gamma_D=0.5, gamma_N=0.3, gamma_post=0.8, rmse=0.0)
    N, D, bits = (g.ravel() for g in np.meshgrid([1e3, 1e4], [1e5, 1e6], [3, 4, 5]))
    fit = sc.fit_precision(N, D, bits, true.predict(N, D, bits))
    got = [fit.C, fit.gamma_D, fit.gamma_N, fit.gamma_post]
    assert np.allclose(got, [0.1, 0.5, 0.3, 0.8], rtol=RTOL)


def test_coarse_rounding_costs_more_than_fine_rounding():
    corpus = sc.text_corpus()
    model = sc.train_lm(corpus, 8, 20).model
    coarse, fine = sc.quantization_degradation(model, corpus, [2, 12])
    assert abs(fine) < 1e-3 < abs(coarse)
