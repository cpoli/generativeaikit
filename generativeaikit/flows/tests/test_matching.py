"""Flow matching, rectified flow, stochastic interpolants and OT-CFM."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from generativeaikit import flows
from generativeaikit import neural as nn


@pytest.mark.parametrize("method", flows.MATCHING_METHODS)
def test_targets_are_the_time_derivative_of_the_path(method: str) -> None:
    gen = np.random.default_rng(0)
    x0, x1, z = gen.normal(size=(3, 6, 2))
    t = gen.uniform(0.05, 0.95, size=6)
    h = 1e-6
    _, u = flows.matching_targets(x0, x1, t, method, 0.3, z)
    up = flows.matching_targets(x0, x1, t + h, method, 0.3, z)[0]
    down = flows.matching_targets(x0, x1, t - h, method, 0.3, z)[0]
    if method == "otcfm":  # the noise is constant in t: the target is the straight velocity
        assert np.allclose(u, x1 - x0)
    else:
        assert np.allclose(u, (up - down) / (2 * h), atol=1e-7)
    xt0 = flows.matching_targets(x0, x1, np.zeros(6), method, 0.3, z)[0]
    xt1 = flows.matching_targets(x0, x1, np.ones(6), method, 0.3, z)[0]
    assert np.allclose(xt0, x0 + (0.3 * z if method == "otcfm" else 0))
    assert np.allclose(
        xt1, x1 + (0.3 * z if method == "otcfm" else 0) + (0.3 * x0 if method == "fm" else 0)
    )


def test_targets_default_to_no_noise() -> None:
    a, b = np.ones((2, 2)), np.zeros((2, 2))
    xt, _ = flows.matching_targets(a, b, [0.5, 0.5], "trig", sigma=1.0)
    assert np.allclose(xt, np.cos(np.pi / 4))


def test_unknown_methods_times_and_solvers_are_rejected() -> None:
    v = flows.TanhMLP([2, 4, 2], time=True)
    with pytest.raises(ValueError, match="method"):
        flows.matching_targets(np.zeros((1, 2)), np.zeros((1, 2)), [0.0], "ddpm")
    with pytest.raises(ValueError, match="distribution"):
        flows.sample_times(3, "beta")
    with pytest.raises(ValueError, match="method"):
        flows.fit_matching(v, np.zeros((4, 2)), method="ddpm")
    with pytest.raises(ValueError, match="times"):
        flows.fit_matching(v, np.zeros((4, 2)), times="beta")
    with pytest.raises(ValueError, match="solver"):
        flows.integrate(v, np.zeros((1, 2)), solver="heun")


def test_ot_pairing_minimizes_the_total_squared_distance() -> None:
    gen = np.random.default_rng(1)
    a, b = gen.normal(size=(2, 6, 2))
    paired = flows.ot_pairing(a, b)
    best = min(((a - b[list(p)]) ** 2).sum() for p in itertools.permutations(range(6)))
    assert abs(((a - paired) ** 2).sum() - best) < 1e-12
    assert sorted(map(tuple, paired)) == sorted(map(tuple, b))


def test_logit_normal_times_have_the_logit_normal_law() -> None:
    t = flows.sample_times(40000, "logit_normal", loc=0.5, scale=0.8, seed=0)
    logit = np.log(t / (1 - t))
    assert abs(logit.mean() - 0.5) < 0.02 and abs(logit.std() - 0.8) < 0.02
    u = flows.sample_times(40000, "uniform", seed=np.random.default_rng(0))
    assert abs(u.mean() - 0.5) < 0.01 and u.min() >= 0 and u.max() < 1


def test_integrate_euler_and_rk4_agree_for_a_constant_field() -> None:
    v = flows.TanhMLP([2, 4, 2], time=True, scale=0.0, rng=0)
    v.layers[-1].bias.data[...] = [1.0, -2.0]
    x0 = np.zeros((3, 2))
    for solver in ("euler", "rk4"):
        assert np.allclose(flows.integrate(v, x0, 3, solver), [[1.0, -2.0]] * 3)


@pytest.mark.parametrize(("method", "times"), [("fm", "uniform"), ("otcfm", "logit_normal")])
def test_fit_matching_learns_a_shifted_gaussian(method: str, times: str) -> None:
    data = np.random.default_rng(0).normal(size=(512, 2)) * 0.5 + 2.0
    v = flows.TanhMLP([2, 32, 2], time=True, rng=0)
    batch = 32 if method == "otcfm" else 128  # exact OT pairing costs ~batch^2 Python steps
    r = flows.fit_matching(v, data, method, steps=150, batch=batch, lr=1e-2, times=times)
    assert r.method == method and r.seconds > 0
    assert r.losses[-30:].mean() < 0.5 * r.losses[:10].mean()
    x = flows.integrate(v, np.random.default_rng(1).normal(size=(2000, 2)), 16, "rk4")
    assert np.allclose(x.mean(0), 2.0, atol=0.2)


def test_fit_matching_time_loc_shifts_logit_normal_times() -> None:
    data = np.random.default_rng(0).normal(size=(256, 2))
    runs = {}
    for loc in (0.0, 3.0):
        v = flows.TanhMLP([2, 8, 2], time=True, rng=0)
        runs[loc] = flows.fit_matching(
            v, data, "rectified", steps=5, times="logit_normal", time_loc=loc
        )
    v = flows.TanhMLP([2, 8, 2], time=True, rng=0)
    default = flows.fit_matching(v, data, "rectified", steps=5, times="logit_normal")
    assert np.array_equal(default.losses, runs[0.0].losses)
    assert not np.allclose(runs[0.0].losses, runs[3.0].losses)


def test_reflow_straightens_the_flow() -> None:
    data = np.random.default_rng(0).normal(size=(512, 2)) * 0.3 + np.array([[2.0, 0.0]]) * np.sign(
        np.random.default_rng(1).normal(size=(512, 1))
    )
    v = flows.TanhMLP([2, 32, 2], time=True, rng=0)
    flows.fit_matching(v, data, "rectified", steps=300, batch=128, lr=1e-2)
    before = flows.steps_report(v, n=256, steps=(1, 8))
    x0, x1 = flows.reflow_pairs(v, 1024, steps=16, seed=2)
    assert x0.shape == x1.shape == (1024, 2)
    w = flows.TanhMLP([2, 32, 2], time=True, rng=0)
    flows.fit_matching(w, None, "rectified", steps=300, batch=128, lr=1e-2, pairs=(x0, x1))  # type: ignore[arg-type]
    after = flows.steps_report(w, n=256, steps=(1, 8))
    assert after.straightness < before.straightness
    assert after.error[0] < before.error[0]
    assert np.all(np.diff(before.error) < 0) and list(before.steps) == [1, 8]


def test_straightness_of_a_curved_field_is_positive_and_known() -> None:
    # v(x, t) = 2 t a has x_1 - x_0 = a and S = int_0^1 |a - 2 t a|^2 dt = |a|^2 / 3.
    v = flows.TanhMLP([2, 4, 2], time=True, scale=0.0, rng=0)
    last = v.layers[-1]
    v.layers[0].weight.data[...] = 0.0
    v.layers[0].weight.data[-1, 0] = 1e-4  # tanh(1e-4 t) ~ 1e-4 t through hidden unit 0
    last.weight.data[...] = 0.0
    last.weight.data[0] = np.array([3.0, 4.0]) * 2e4
    r = flows.steps_report(v, n=4, steps=(1,), fine=2000)
    assert abs(r.straightness - 25 / 3) < 0.02
    assert r.error[0] > 0
    with nn.no_grad():
        assert np.allclose(v(nn.Tensor(np.zeros((1, 2))), 0.5).data, [[3.0, 4.0]], atol=1e-6)
