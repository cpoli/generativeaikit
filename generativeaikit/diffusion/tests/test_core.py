"""Gaussian-mixture identities, schedules and the discrete posterior, against closed forms."""

import numpy as np
import pytest

from generativeaikit import diffusion as df

M = df.GaussianMixture(np.array([[-1.0, 0.0], [1.0, 1.0]]), np.array([0.3, 0.7]), 0.5)
X = np.random.default_rng(0).normal(size=(6, 2))


def test_score_is_gradient_of_log_prob():
    h, num = 1e-5, np.zeros_like(X)
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        num[:, j] = (M.log_prob(X + e) - M.log_prob(X - e)) / (2 * h)
    assert np.allclose(M.score(X), num, atol=1e-6)
    assert np.allclose(M.score_divergence(X), df.fd_divergence(M.score, X), atol=1e-5)
    assert np.allclose(M.responsibilities(X).sum(1), 1.0)
    assert np.allclose(M.component_score(X, 0), -(X - M.means[0]) / 0.25)
    assert M.dim == 2


def test_tweedie_denoiser_and_noised_mixture():
    a, s = 0.6, 0.8
    noisy = M.noised(a, s)
    assert np.allclose(noisy.std, np.sqrt(a**2 * 0.25 + s**2))
    assert np.allclose(M.denoise(X, a, s), (X + s**2 * noisy.score(X)) / a)
    x, labels = M.sample(20000, 1)
    assert abs((labels == 1).mean() - 0.7) < 0.02 and x.shape == (20000, 2)


def test_schedules():
    s = df.linear_schedule(100)
    assert s.T == 100 and np.allclose(s.alpha_bars[1:], np.cumprod(1 - s.betas))
    r = df.respace(s, 10)
    assert r.T == 10 and r.timesteps[-1] == 100
    assert np.allclose(r.alpha_bars[1:], s.alpha_bars[r.timesteps])
    with pytest.raises(ValueError):
        df.respace(s, 101)
    c = df.schedule_from_alpha_bars(s.alpha_bars)
    assert np.allclose(c.betas, s.betas) and c.timesteps.tolist() == list(range(1, 101))
    assert np.all(np.diff(df.snr(df.cosine_schedule(50))) < 0)
    # posterior mean is the mean of x_{t-1} | x_t, x_0 by Bayes on the Gaussian chain
    x0, xt, t = np.ones((1, 1)), np.zeros((1, 1)), 5
    ab, b = s.alpha_bars, s.betas[t - 1]
    prec = 1 / (1 - ab[t - 1]) + (1 - b) / b
    mean = (np.sqrt(ab[t - 1]) / (1 - ab[t - 1]) * x0 + np.sqrt(1 - b) / b * xt) / prec
    assert np.allclose(s.posterior_mean(x0, xt, t), mean)
    assert np.allclose(s.posterior_variance()[t - 1], 1 / prec)


def test_mixture_eps_and_from_points():
    s = df.linear_schedule(100)
    x, labels = M.sample(4000, 2)
    fit = df.mixture_from_points(x, labels, 0.5)
    assert np.allclose(fit.means, M.means, atol=0.05)
    a, b = np.sqrt(s.alpha_bars[30]), np.sqrt(1 - s.alpha_bars[30])
    assert np.allclose(df.mixture_eps(M, s)(X, 30), -b * M.noised(a, b).score(X))


def test_sdes():
    vp, ve = df.VPSDE(), df.VESDE()
    for sde in (vp, ve):
        a, sig = sde.marginal(0.5)
        h = 1e-5
        # d sigma^2/dt follows the SDE's variance ODE for a point mass at 1
        a2, s2 = sde.marginal(0.5 + h)
        a1, s1 = sde.marginal(0.5 - h)
        dvar = (s2**2 - s1**2) / (2 * h)
        drift_lin = sde.drift(np.ones((1, 1)), 0.5)[0, 0]  # f(x) = c x
        assert abs(dvar - (2 * drift_lin * sig**2 + sde.diffusion(0.5) ** 2)) < 1e-4
        assert abs(sde.drift_divergence(3, 0.5) - 3 * drift_lin) < 1e-10
        assert sde.prior_std() > 0 and a > 0


def _brute_posterior(p, xt, t, x0):
    k = np.arange(p.K)
    num = p.Qbar[t - 1][x0, k] * p.Q[t - 1][k, xt]
    return num / num.sum()


@pytest.mark.parametrize("make", [df.uniform_process, df.absorbing_process])
def test_discrete_posterior_by_bayes(make):
    p = make(3, 6)
    assert np.allclose(p.Qbar[-1].sum(1), 1.0)
    for t in (2, 4, 6):
        for xt in range(p.K):
            M_ = p.posterior_matrix(np.array([xt]), t, 3)[0]
            for x0 in range(3):
                if p.Qbar[t][x0, xt] > 0:
                    assert np.allclose(M_[x0], _brute_posterior(p, xt, t, x0))
                else:
                    assert np.allclose(M_[x0], 0.0)
            one = np.eye(3)[[0]]
            if p.Qbar[t][0, xt] > 0:
                assert np.allclose(p.posterior_probs(np.array([xt]), one, t)[0], M_[0])
    assert np.allclose(p.posterior_matrix(np.array([1]), 1, 3)[0, 1], np.eye(p.K)[1])
    assert np.allclose(p.q_probs(np.array([0]), 0), np.eye(p.K)[[0]])


def test_bound_total():
    b = df.VariationalBound(1.0, np.array([0.5, 0.25]), 2.0)
    assert abs(b.total - 3.75) < 1e-10
