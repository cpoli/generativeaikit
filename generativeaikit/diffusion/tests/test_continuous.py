"""Samplers and objectives on Gaussian mixtures, whose exact scores are known."""

import numpy as np
import pytest

from generativeaikit import diffusion as df
from generativeaikit import neural as nn

M = df.GaussianMixture(np.array([[-1.5, 0.0], [1.5, 0.0]]), np.ones(2) / 2, 0.3)
G = df.GaussianMixture(np.zeros((1, 2)), np.ones(1), 1.0)
S = df.linear_schedule(200, 1e-3, 0.05)


def test_ddpm_sampler_matches_mixture():
    rng = np.random.default_rng(0)
    out = df.ddpm_sample(df.mixture_eps(M, S), (2000, 2), S, rng, save_every=50, clip=5.0)
    cover = df.mode_coverage(out.x, M)
    assert np.all(np.abs(cover - 0.5) < 0.05) and out.path.shape == (5, 2000, 2)
    post = df.ddpm_sample(df.mixture_eps(M, S), (10, 2), S, rng, "posterior", x_T=np.zeros((10, 2)))
    assert post.path.shape == (2, 10, 2)
    arr = df.ddpm_sample(df.mixture_eps(M, S), (5, 2), S, rng, S.betas, save_every=199)
    assert arr.path.shape == (3, 5, 2)
    with pytest.raises(ValueError):
        df.reverse_variance(S, "nope")


def test_ddpm_loss_is_zero_for_exact_eps_on_point_mass():
    class Exact(nn.Module):
        def forward(self, x, t, y=None):
            ab = S.alpha_bars[np.rint(t * S.T).astype(int)][:, None]
            return x * (1.0 / np.sqrt(1 - ab))  # x0 = 0, so eps = x_t / sqrt(1 - abar)

    rng = np.random.default_rng(0)
    loss = df.ddpm_loss(Exact(), np.zeros((16, 2)), S, rng, y=np.zeros(16, int), p_uncond=0.5)
    assert df.ddpm_loss(Exact(), np.zeros((4, 2)), S, rng, y=np.zeros(4, int)).item() < 1e-20
    assert loss.item() < 1e-20
    net = df.ScoreMLP(2, 8, depth=1, n_classes=2, rng=0)
    eps = df.model_eps(net, S.T, y=1)(np.zeros((3, 2)), 10)
    assert eps.shape == (3, 2)
    assert df.model_eps(net, S.T)(np.zeros((3, 2)), 10).shape == (3, 2)


def test_ddim_inversion_round_trips_and_eta():
    s = df.respace(df.linear_schedule(1000), 50)
    fn = df.mixture_eps(M, df.linear_schedule(1000))
    x0 = M.sample(200, 0)[0]
    inv = df.ddim_invert(fn, x0, s)
    back = df.ddim_sample(fn, inv.x, s, save_every=10)
    assert np.abs(back.x - x0).mean() < 0.04 and back.path.shape == (6, 200, 2)
    s2 = df.respace(df.linear_schedule(1000), 100)
    err2 = np.abs(df.ddim_sample(fn, df.ddim_invert(fn, x0, s2).x, s2).x - x0).mean()
    assert err2 < 0.6 * np.abs(back.x - x0).mean()  # first order: halves with twice the steps
    assert abs(inv.x.std() - 1.0) < 0.15  # x_T is close to standard normal
    with pytest.raises(ValueError):
        df.ddim_sample(fn, inv.x, s, eta=1.0)
    noisy = df.ddim_sample(fn, inv.x, s, eta=1.0, rng=np.random.default_rng(0), save_every=7)
    assert noisy.path.shape[0] == 9 and not np.allclose(noisy.x, back.x)
    assert np.allclose(df.ddim_sigma(s, 1.0) ** 2, s.posterior_variance())


def test_bound_is_tight_with_true_reverse_variance():
    rng = np.random.default_rng(0)
    x = G.sample(400, 0)[0]
    exact = -G.log_prob(x).mean()
    var = df.gaussian_reverse_variance(S, 1.0)
    tight = df.variational_bound(df.mixture_eps(G, S), x, S, rng, var)
    loose = df.variational_bound(df.mixture_eps(G, S), x, S, rng, "posterior")
    assert abs(tight.total - exact) < 0.05 and loose.total > tight.total
    assert (
        abs(
            df.gaussian_kl(np.ones(1), np.full(1, 2.0), np.zeros(1), np.ones(1))[0]
            - 0.5 * (np.log(0.5) + 3 - 1)
        )
        < 1e-10
    )


def test_improved_variances():
    s = df.linear_schedule(20, 1e-2, 0.2)
    v = df.clipped_posterior_variance(s)
    assert v[0] == v[1] and np.allclose(v[1:], s.posterior_variance()[1:])
    one = df.linear_schedule(1)
    assert df.clipped_posterior_variance(one)[0] == one.betas[0]
    assert np.allclose(df.interpolated_variance(0.0, s), v)
    target = df.gaussian_reverse_variance(s, 0.5)
    w = df.optimal_interpolation(s, target)
    assert np.all((w >= 0) & (w <= 1))
    assert np.allclose(df.interpolated_variance(w, s)[1:], target[1:])
    assert np.allclose(df.gaussian_reverse_variance(s, 0.0)[1:], s.posterior_variance()[1:])


def test_reverse_sde_and_flow_ode():
    rng = np.random.default_rng(0)
    for sde in (df.VPSDE(), df.VESDE(0.01, 5.0)):
        score = df.mixture_score(M, sde)
        xT = rng.standard_normal((1000, 2)) * sde.prior_std()
        sde_out = df.reverse_sde_sample(score, sde, xT, 300, rng, save_every=100)
        ode_out = df.probability_flow_sample(score, sde, xT, 100, save_every=50)
        for out in (sde_out, ode_out):
            assert np.all(np.abs(df.mode_coverage(out.x, M) - 0.5) < 0.06)
        assert sde_out.path.shape[0] == 4 and ode_out.path.shape[0] == 3
    assert df.reverse_sde_sample(score, sde, xT[:3], 7, rng, save_every=5).path.shape[0] == 3
    assert df.probability_flow_sample(score, sde, xT[:3], 7, save_every=5).path.shape[0] == 3


def test_ode_likelihood_with_exact_divergence():
    sde, x = df.VPSDE(), M.sample(4, 0)[0]

    def div(z, t):
        return M.noised(*sde.marginal(t)).score_divergence(z)

    ll = df.ode_log_likelihood(df.mixture_score(M, sde), sde, x, 200, divergence=div)
    assert np.abs(ll - M.noised(*sde.marginal(1e-3)).log_prob(x)).max() < 0.01


def test_score_matching_fits_recover_gaussian_precision():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 2)) * np.array([0.5, 2.0]) + np.array([1.0, -1.0])
    fit = df.ism_fit(x)
    assert fit.degree == 2 and df.monomials(2, 2).shape == (5, 2)
    true = -(x[:5] - [1.0, -1.0]) / np.array([0.25, 4.0])
    assert np.allclose(df.polynomial_score(fit, x[:5]), true, atol=0.1)
    dsm = df.dsm_fit(x, 0.1, rng, draws=2)
    # denoising score matching fits the score of the data convolved with N(0, sigma^2)
    smooth = -(x[:5] - [1.0, -1.0]) / (np.array([0.25, 4.0]) + 0.01)
    assert np.allclose(df.polynomial_score(dsm, x[:5]), smooth, atol=0.15)
    # log density differences agree with the Gaussian's
    lp = df.polynomial_log_density(fit, x[:5])
    q = -0.5 * (((x[:5] - [1.0, -1.0]) / [0.5, 2.0]) ** 2).sum(1)
    assert np.allclose(lp - lp[0], q - q[0], atol=0.1)


def test_ncsn_dsm_loss_minimized_by_true_score():
    sig = df.ncsn_sigmas(2.0, 0.1, 5)
    assert np.allclose(sig[[0, -1]], [2.0, 0.1]) and np.all(np.diff(sig) < 0)
    assert np.allclose(df.noise_level(np.e**4), 1.0)

    class True_(nn.Module):  # F = sigma s(x~), for x ~ N(0, I): s = -x / (1 + sigma^2)
        def forward(self, x, t, y=None):
            s = np.exp(4 * t)[:, None]
            return x * nn.Tensor(-s / (1 + s**2))

    rng = np.random.default_rng(0)
    x = rng.standard_normal((20000, 2))
    best = df.dsm_loss(True_(), x, sig, rng).item()
    zero = df.dsm_loss(df.ScoreMLP(2, 8, 1, rng=0), x * 0 + x, sig, rng)
    zero.backward()
    assert best < zero.item()
    assert df.model_score(True_())(np.ones((2, 2)), 0.5).shape == (2, 2)
    assert np.allclose(df.model_score(True_())(np.ones((1, 1)), 0.5), -1 / 1.25)


def test_langevin_samplers():
    rng = np.random.default_rng(0)
    out = df.langevin_sample(G.score, np.zeros((3000, 2)) + 3, 0.05, 400, rng, save_every=100)
    assert abs(out.x.mean()) < 0.1 and abs(out.x.var() - 1.0) < 0.1
    assert out.path.shape[0] == 5
    assert df.langevin_sample(G.score, np.zeros((2, 2)), 0.1, 3, rng, 2).path.shape[0] == 3

    def score(x, s):
        return M.noised(1.0, s).score(x)

    sigmas = df.ncsn_sigmas(3.0, 0.01, 10)
    ann = df.annealed_langevin(score, rng.uniform(-3, 3, (1000, 2)), sigmas, rng, 50)
    assert np.all(np.abs(df.mode_coverage(ann.x, M) - 0.5) < 0.08)
    assert ann.path.shape[0] == 11
