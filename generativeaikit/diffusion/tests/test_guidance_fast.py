"""Guidance, EDM, progressive distillation and consistency models with exact denoisers."""

import numpy as np
import pytest

from generativeaikit import diffusion as df
from generativeaikit import neural as nn

M = df.GaussianMixture(np.array([[-1.5, 0.0], [1.5, 0.0]]), np.ones(2) / 2, 0.3)
S = df.linear_schedule(200, 1e-3, 0.05)


def test_classifier_guidance_concentrates_on_class():
    rng = np.random.default_rng(0)
    g = df.exact_classifier_grad(M, S, 1)
    for scale, lo in ((1.0, 0.95), (4.0, 0.98)):
        eps = df.classifier_guided_eps(df.mixture_eps(M, S), g, scale, S)
        out = df.ddpm_sample(eps, (1000, 2), S, rng)
        assert df.mode_coverage(out.x, M)[1] > lo
    # scale 1 with the exact gradient is the score of the class-conditional component
    x = rng.normal(size=(4, 2))
    a, s = np.sqrt(S.alpha_bars[50]), np.sqrt(1 - S.alpha_bars[50])
    want = -s * df.GaussianMixture(M.means[[1]], np.ones(1), 0.3).noised(a, s).score(x)
    assert np.allclose(df.classifier_guided_eps(df.mixture_eps(M, S), g, 1.0, S)(x, 50), want)


def test_cfg_with_w_zero_is_conditional_and_extrapolates():
    rng = np.random.default_rng(0)
    c = df.mixture_eps(df.GaussianMixture(M.means[[1]], np.ones(1), 0.3), S)
    u = df.mixture_eps(M, S)
    x = rng.normal(size=(3, 2))
    assert np.allclose(df.cfg_eps(c, u, 0.0)(x, 10), c(x, 10))
    assert np.allclose(df.cfg_eps(c, u, 2.0)(x, 10), 3 * c(x, 10) - 2 * u(x, 10))


def test_classifier_grad_matches_finite_differences():
    clf = df.ScoreMLP(2, 8, depth=1, out=2, rng=0)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 2))
    loss = df.classifier_loss(clf, x, np.array([0, 1, 1]), S, rng)
    assert loss.shape == () and loss.item() > 0
    g = df.classifier_grad(clf, S.T, 1)(x, 20)

    def logp(z):
        with nn.no_grad():
            return nn.log_softmax(clf(nn.Tensor(z), np.full(len(z), 0.1))).data[:, 1]

    h, num = 1e-6, np.zeros_like(x)
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        num[:, j] = (logp(x + e) - logp(x - e)) / (2 * h)
    assert np.allclose(g, num, atol=1e-6)


def _exact_denoiser(m):
    return lambda x, s: m.denoise(x, 1.0, s)


def test_edm_heun_beats_euler():
    sig = df.karras_sigmas(10, 0.002, 20.0)
    assert sig[-1] == 0 and np.all(np.diff(sig) < 0)
    z = np.random.default_rng(0).standard_normal((500, 2)) * sig[0]
    fine = df.edm_sample(_exact_denoiser(M), z, df.karras_sigmas(400, 0.002, 20.0)).x
    heun = df.edm_sample(_exact_denoiser(M), z, sig)
    euler = df.edm_sample(_exact_denoiser(M), z, sig, solver="euler")
    assert heun.nfe == 19 and euler.nfe == 10 and heun.path.shape == (11, 500, 2)
    assert np.abs(heun.x - fine).mean() < np.abs(euler.x - fine).mean()
    with pytest.raises(ValueError):
        df.edm_sample(_exact_denoiser(M), z, sig, solver="rk4")


def test_edm_preconditioning_and_loss():
    c = df.edm_precondition(np.array([1e-12, 1e6]))
    assert np.allclose(c.c_skip, [1.0, 0.0]) and abs(c.c_out[0]) < 1e-10
    c = df.edm_precondition(0.3)
    # c_out^2 = Var[x0 | x] scaled: c_skip sigma_data^2 + c_out^2 = sigma_data^2 (eq. 7)
    assert abs(c.c_skip * 0.25 + c.c_out**2 - 0.25) < 1e-10
    assert abs((c.c_in**2) * (0.25 + 0.09) - 1.0) < 1e-10

    class Exact(nn.Module):  # F = (D - c_skip y) / c_out with D the exact denoiser of N(0, .25)
        def forward(self, x, c_noise):
            s = np.exp(4 * c_noise)[:, None]
            cc = df.edm_precondition(s)
            y = x.data / cc.c_in
            d = y * 0.25 / (0.25 + s**2)
            return nn.Tensor((d - cc.c_skip * y) / cc.c_out)

    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 1)) * 0.5
    best = df.edm_loss(Exact(), x, rng).item()
    rand = df.edm_loss(df.ScoreMLP(1, 8, 1, rng=0), x, rng).item()
    assert best < rand
    out = df.edm_denoiser(Exact())(np.ones((2, 1)), 0.5)
    assert np.allclose(out, 0.25 / 0.5)


def test_progressive_distillation_target_and_loss():
    a, s = df.cosine_alpha_sigma(np.array([0.0, 1.0]))
    assert np.allclose(a, [1.0, 0.0]) and np.allclose(s, [0.0, 1.0])
    rng = np.random.default_rng(0)
    z, z2 = rng.normal(size=(3, 2)), rng.normal(size=(3, 2))
    t, t2 = np.array([0.9, 0.5, 0.3]), np.array([0.7, 0.3, 0.1])
    x = df.distillation_target(z, t, z2, t2)
    for i in range(3):
        assert np.allclose(df.ddim_step(x[i : i + 1], z[i : i + 1], t[i], t2[i]), z2[i])
    one = df.distillation_target(z[:1], 0.9, z2[:1], 0.7)
    assert np.allclose(df.ddim_step(one, z[:1], 0.9, 0.7), z2[:1])
    point = df.GaussianMixture(np.array([[1.0, -1.0]]), np.ones(1), 1e-6)

    def teacher(zz, tt):
        return point.denoise(zz, *map(float, df.cosine_alpha_sigma(tt)))

    class Exact(nn.Module):  # a point mass: every DDIM step predicts the point
        def forward(self, zz, tt):
            return nn.Tensor(np.broadcast_to([1.0, -1.0], zz.shape).copy())

    loss = df.distillation_loss(Exact(), teacher, np.tile([1.0, -1.0], (16, 1)), 4, rng)
    assert loss.item() < 1e-6
    out = df.denoiser_sample(df.model_x(Exact()), rng.normal(size=(5, 2)), 2)
    assert np.allclose(out.x, [1.0, -1.0]) and out.path.shape == (3, 5, 2)


def test_consistency_boundary_ema_and_sampling():
    cs, co = df.consistency_coeffs(np.array([0.002, 10.0]))
    assert np.allclose([cs[0], co[0]], [1.0, 0.0])
    net = df.ScoreMLP(2, 8, depth=1, rng=0)
    f = df.consistency_fn(net)
    x = np.random.default_rng(0).normal(size=(4, 2))
    assert np.allclose(f(x, 0.002), x)  # f(x, sigma_min) = x for any network
    sig = df.karras_sigmas(8, 0.002, 20.0)[:-1][::-1].copy()
    tgt = df.ScoreMLP(2, 8, depth=1, rng=0)
    rng = np.random.default_rng(0)
    loss = df.consistency_loss(net, tgt, _exact_denoiser(M), M.sample(64, 0)[0], sig, rng)
    loss.backward()
    assert loss.item() >= 0 and net.parameters()[0].grad is not None
    online = df.ScoreMLP(2, 8, depth=1, rng=1)
    before = tgt.parameters()[0].data.copy()
    df.ema_update(tgt, online, 0.5)
    assert np.allclose(tgt.parameters()[0].data, 0.5 * before + 0.5 * online.parameters()[0].data)

    def exact_f(z, s):  # the exact consistency function for a point mass at (1, -1)
        return np.broadcast_to([1.0, -1.0], z.shape)

    out = df.consistency_sample(exact_f, rng.normal(size=(3, 2)), np.array([20.0, 1.0]), rng)
    assert np.allclose(out.x, [1.0, -1.0]) and out.nfe == 2
