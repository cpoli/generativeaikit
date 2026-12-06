"""D3PM, masked diffusion (LLaDA) and the latent diffusion LM, with oracle denoisers."""

import numpy as np
import pytest

from generativeaikit import diffusion as df
from generativeaikit import neural as nn

TARGET = np.array([[0, 2, 3, 1]])


def _oracle(xt, t):
    return np.eye(4)[np.broadcast_to(TARGET, xt.shape)]


@pytest.mark.parametrize("make", [df.uniform_process, df.absorbing_process])
def test_d3pm_sample_with_oracle_and_loss(make):
    p = make(4, 6)
    out = df.d3pm_sample(_oracle, p, (8, 4), np.random.default_rng(0))
    assert (out == TARGET).all() and df.dyck_valid(out).all()
    net = df.TokenDenoiser(p.K, 4, length=4, d=8, layers=1, heads=2, rng=0)
    rng = np.random.default_rng(0)
    loss = df.d3pm_loss(net, np.tile(TARGET, (6, 1)), p, rng)
    loss.backward()
    assert np.isfinite(loss.item()) and loss.item() > 0
    probs = df.model_x0_probs(net, p.T)(np.tile(TARGET, (2, 1)), 3)
    assert probs.shape == (2, 4, 4) and np.allclose(probs.sum(-1), 1)


def test_categorical_frequencies():
    probs = np.tile([0.2, 0.5, 0.3], (20000, 1))
    draws = df.categorical(probs, np.random.default_rng(0))
    assert np.allclose(np.bincount(draws, minlength=3) / 20000, [0.2, 0.5, 0.3], atol=0.01)


def test_masked_loss_respects_prompt_and_equals_ce_bound():
    calls = []

    def uniform(ids):
        calls.append(ids)
        return nn.Tensor(np.zeros(ids.shape + (5,)))

    x0 = np.random.default_rng(0).integers(0, 5, (3000, 4))
    loss = df.masked_loss(uniform, x0, 5, np.random.default_rng(1), prompt_len=2)
    assert (calls[0][:, :2] == x0[:, :2]).all()
    # half the tokens are maskable, E[1[masked]/t] = 1: loss = log 5 / 2
    assert abs(loss.item() - np.log(5) / 2) < 0.05
    net = df.TokenDenoiser(6, 5, length=4, d=8, layers=1, heads=2, timed=False, rng=0)
    assert df.model_logits(net)(x0[:2]).shape == (2, 4, 5)


def test_llada_branches():
    target = np.array([3, 1, 4, 1, 5])

    def oracle(ids):
        return 10.0 * np.eye(6)[np.broadcast_to(target, ids.shape)]

    rng = np.random.default_rng(0)
    for kw in ({"remasking": "random"}, {"temperature": 0.5}):
        out = df.llada_sample(oracle, np.array([[3, 1]]), 3, 6, 3, rng, **kw)
        assert out.tolist() == [target.tolist()]
    with pytest.raises(ValueError):
        df.llada_sample(oracle, np.array([[3]]), 2, 6, 2, rng, remasking="top")


def test_low_confidence_remasking_unmasks_confident_first():
    def oracle(ids):  # position 1 is confident, position 0 is not
        z = np.zeros(ids.shape + (3,))
        z[..., 0, 0], z[..., 1, 1] = 0.1, 10.0
        return z

    seen = []

    def spy(ids):
        seen.append(ids.copy())
        return oracle(ids)

    df.llada_sample(spy, np.zeros((1, 0), dtype=np.int64), 2, 2, 2, np.random.default_rng(0))
    assert seen[1].tolist() == [[2, 1]]


def test_latent_lm_pieces():
    kl = df.latent_kl(nn.Tensor(np.ones((2, 3))), nn.Tensor(np.zeros((2, 3))))
    assert abs(kl.item() - 1.5) < 1e-10
    vae = df.TextVAE(4, 6, latent=3, hidden=16, rng=0)
    ids = np.random.default_rng(0).integers(0, 4, (8, 6))
    rng = np.random.default_rng(0)
    loss = df.vae_loss(vae, ids, rng)
    loss.backward()
    assert loss.item() > 0
    z = df.encode_latents(vae, ids)
    assert z.shape == (8, 3) and df.decode_latents(vae, z).shape == (8, 6)
    base = df.linear_schedule(100)
    zero = df.GaussianMixture(np.zeros((1, 3)), np.ones(1), 1e-3)
    eps = df.mixture_eps(zero, base)
    out = df.latent_sample(eps, vae, df.respace(base, 10), 4, z[0], np.full(3, 1e-6), rng)
    assert (out == df.decode_latents(vae, z[:1])).all()
