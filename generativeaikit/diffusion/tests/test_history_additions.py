"""Tests of Tweedie's formula, VDM, the inverse problems, DPM-Solver, ControlNet, SEDD and DMD."""

from itertools import product

import numpy as np
import pytest

from generativeaikit import diffusion as df
from generativeaikit import neural as nn

_ANGLES = 2 * np.pi * np.arange(8) / 8
RING = df.GaussianMixture(
    2 * np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], axis=1), np.ones(8) / 8, 0.2
)


def _dyck():
    every = np.array(list(product((0, 1), repeat=8)))
    return every[df.dyck_valid(every)]


def test_robbins_estimate_is_the_ratio_of_counts():
    # (k + 1) N(k + 1) / N(k) with N = [2, 1, 1]
    estimate = df.robbins_estimate(np.array([0, 0, 1, 2]))
    assert np.allclose(estimate, [0.5, 0.5, 2.0, 0.0], rtol=1e-6)


def test_tweedie_gives_the_posterior_mean():
    sde = df.VPSDE()
    x = np.random.default_rng(0).standard_normal((50, 2))
    alpha, sigma = sde.marginal(0.4)
    score = df.mixture_score(RING, sde)(x, 0.4)
    x0 = df.tweedie(x, score, alpha, sigma)
    assert np.allclose(x0, RING.denoise(x, alpha, sigma), rtol=1e-6, atol=1e-9)


def test_half_log_snr_round_trip():
    sde = df.VPSDE()
    times = [0.01, 0.3, 0.9]
    back = [df.time_from_half_log_snr(sde, df.half_log_snr(sde, t)) for t in times]
    assert np.allclose(back, times, rtol=1e-6)


def test_dpm_solvers_converge_and_higher_order_is_better():
    sde = df.VPSDE()
    score = df.mixture_score(RING, sde)
    start = np.random.default_rng(0).standard_normal((100, 2))
    reference = df.dpm_solver_sample(score, sde, start, 200, order=3).x

    def error(x):
        return np.sqrt(np.mean(np.sum((x - reference) ** 2, axis=1)))

    first, second, third = (
        error(df.dpm_solver_sample(score, sde, start, 48 // k, order=k).x) for k in (1, 2, 3)
    )
    multistep = error(df.dpm_solver_pp_sample(score, sde, start, 48).x)
    assert third < second < first
    assert multistep < first
    with pytest.raises(ValueError, match="order must be 1, 2 or 3"):
        df.dpm_solver_sample(score, sde, start, 4, order=4)


def test_sdedit_stays_closer_to_the_guide_from_a_lower_level():
    s = df.linear_schedule(100, 1e-3, 0.15)
    guide = np.tile([1.5, 0.3], (100, 1))
    moved = [
        np.linalg.norm(
            df.sdedit(df.mixture_eps(RING, s), guide, s, start, np.random.default_rng(0)) - guide,
            axis=1,
        ).mean()
        for start in (5, 100)
    ]
    assert moved[0] < 0.5 * moved[1]


@pytest.mark.parametrize("resample", [1, 3])
def test_repaint_keeps_the_known_values(resample):
    s = df.linear_schedule(50, 1e-3, 0.3)
    known = np.tile([np.sqrt(2), 0.0], (50, 1))
    mask = np.array([True, False])
    x = df.repaint_sample(
        df.mixture_eps(RING, s), known, mask, s, np.random.default_rng(0), resample=resample
    )
    assert np.allclose(x[:, 0], np.sqrt(2), rtol=1e-6)
    assert np.ptp(x[:, 1]) > 1


def test_dps_moves_towards_the_measurement():
    s = df.linear_schedule(200, 5e-4, 0.1)
    y, A = np.full((50, 1), np.sqrt(2)), np.array([[1.0, 0.0]])
    x = df.dps_sample(df.mixture_eps(RING, s), y, A, s, np.random.default_rng(0))
    assert np.abs(x @ A.T - y).mean() < 0.2


def test_linear_posterior_matches_importance_weights():
    y, A = np.array([1.0]), np.array([[1.0, 0.5]])
    weights, means, cov = df.linear_posterior(RING, y, A, 0.3)
    assert np.isclose(weights.sum(), 1, rtol=1e-6)
    assert cov.shape == (2, 2)
    x = RING.sample(200_000, 0)[0]
    w = np.exp(-0.5 * ((x @ A.T - y) ** 2).sum(1) / 0.3**2)
    assert np.allclose(weights @ means, w @ x / w.sum(), rtol=1e-6, atol=0.03)


def test_vdm_bound_tightens_with_the_number_of_steps():
    x0 = RING.sample(1000, 0)[0]
    gamma = df.linear_gamma()
    bounds = [
        df.vdm_bound(RING.denoise, x0, gamma, np.random.default_rng(0), T) for T in (30, 300, None)
    ]
    assert bounds[0] > bounds[1] > bounds[2]


def test_vdm_scales_and_fitted_schedule():
    alpha, sigma = df.gamma_scales(np.array([-3.0, 0.0, 5.0]))
    assert np.allclose(alpha**2 + sigma**2, 1, rtol=1e-6)
    assert np.allclose(np.log(sigma**2 / alpha**2), [-3, 0, 5], rtol=1e-6, atol=1e-12)
    x0 = RING.sample(1000, 0)[0]
    fitted = df.low_variance_gamma(RING.denoise, x0, np.random.default_rng(1))
    values = fitted(np.linspace(0, 1, 50))
    assert np.allclose(values[[0, -1]], [-10, 10], rtol=1e-6)
    assert (np.diff(values) > 0).all()
    losses = [
        df.vdm_loss(RING.denoise, x0, g, np.random.default_rng(0))
        for g in (df.linear_gamma(), fitted)
    ]
    assert losses[1].std() < losses[0].std()


def test_exact_logits_and_one_step_sampling():
    dyck = _dyck()
    logits = df.exact_logits(dyck, np.ones(14) / 14, vocab=3, mask_id=2)
    out = logits(np.full((1, 8), 2))
    p = np.exp(out - out.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    assert np.allclose(p[0, :, 1], dyck.mean(0), rtol=1e-6, atol=1e-6)
    x = df.mdlm_sample(logits, 200, 8, 2, steps=64, rng=np.random.default_rng(0))
    assert (x != 2).all()
    assert df.dyck_valid(x).mean() > 0.9


def test_score_entropy_vanishes_only_at_the_true_ratios():
    r = df.absorbing_ratios(np.array([0.2, 0.8]), 0.25)
    assert np.allclose(r, [0.6, 2.4], rtol=1e-6)
    assert np.isclose(df.score_entropy(r, r).sum(), 0, atol=1e-12)
    assert df.score_entropy(1.3 * r, r).sum() > 0


def test_controlnet_starts_as_the_base_and_never_trains_it():
    base = df.ScoreMLP(2, 16, depth=2, rng=0)
    net = df.ControlNet(base, cond_dim=2)
    assert net.base is base
    x = np.random.default_rng(0).standard_normal((5, 2)).astype(np.float32)
    t, cond = np.full(5, 0.5), np.ones((5, 2))
    plain = base(nn.Tensor(x), t).data
    assert np.allclose(net(nn.Tensor(x), t, cond=cond).data, plain, rtol=1e-6)
    assert np.allclose(net(nn.Tensor(x), t).data, plain, rtol=1e-6)
    (net(nn.Tensor(x), t, cond=cond) ** 2).sum().backward()
    names = [n for n, p in net.named_parameters() if np.abs(p.grad).max() > 0]
    assert names
    assert all(n.startswith("zero_out") for n in names)


def test_dmd_gradient_points_from_fake_to_real():
    x = np.random.default_rng(0).standard_normal((50, 2))

    def real(z, t):
        return np.zeros_like(z)

    def fake(z, t):
        return np.ones_like(z)

    rng = np.random.default_rng(1)
    assert np.allclose(df.dmd_gradient(x, real, real, rng), 0, atol=1e-12)
    assert (df.dmd_gradient(x, real, fake, rng) > 0).all()


def test_dmd_loss_has_the_given_gradient():
    x = nn.Tensor(np.zeros((4, 2)), requires_grad=True)
    gradient = np.arange(8.0).reshape(4, 2)
    df.dmd_loss(x, gradient).backward()
    ratio = x.grad.ravel()[1:] / gradient.ravel()[1:]
    assert ratio[0] > 0
    assert np.allclose(ratio, ratio[0], rtol=1e-6)


def test_x_loss_trains_a_denoiser():
    net = df.ScoreMLP(2, 16, depth=1, rng=0)
    loss = df.x_loss(net, RING.sample(64, 0)[0], np.random.default_rng(0))
    loss.backward()
    assert loss.item() > 0
    assert any(np.abs(p.grad).max() > 0 for p in net.parameters())
