"""Feature matching and minibatch discrimination (Salimans et al. 2016)."""

import numpy as np
import pytest

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn


def test_feature_matching_loss_is_the_squared_mean_gap():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(6, 3)), rng.normal(size=(4, 3))
    gap = a.mean(0) - b.mean(0)
    assert abs(adv.feature_matching_loss(nn.Tensor(a), nn.Tensor(b)).item() - gap @ gap) < 1e-12
    res = nn.gradcheck(lambda t: adv.feature_matching_loss(t, nn.Tensor(b)), [nn.Tensor(a, True)])
    assert res.passed


def test_minibatch_discrimination_matches_a_loop():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 3))
    mbd = adv.MinibatchDiscrimination(3, kernels=2, dims=4, rng=2)
    M = (x @ mbd.T.data).reshape(5, 2, 4)
    o = np.zeros((5, 2))
    for i in range(5):
        for j in range(5):
            for b in range(2):
                o[i, b] += np.exp(-np.abs(M[i, b] - M[j, b]).sum())
    out = mbd(nn.Tensor(x)).data
    assert np.allclose(out[:, :3], x) and np.allclose(out[:, 3:], o)
    assert nn.gradcheck(lambda t: mbd.similarity(t).sum(), [nn.Tensor(x, True)]).passed


def test_similarity_separates_collapsed_from_diverse_batches():
    mbd = adv.MinibatchDiscrimination(2, kernels=3, dims=2, rng=0)
    mbd.T.data *= 100  # far-apart rows contribute exp(-large) ~ 0
    collapsed = mbd.similarity(nn.Tensor(np.ones((8, 2)))).data
    spread = np.random.default_rng(0).normal(size=(8, 2))
    diverse = mbd.similarity(nn.Tensor(spread)).data
    assert (
        np.allclose(collapsed, 8) and diverse.min() >= 1 and diverse.max() < 1.5
    )  # self term only


def test_minibatch_critic_logits_depend_on_the_batch():
    D = adv.MinibatchCritic([2, 8], kernels=3, dims=2, rng=0)
    x = np.random.default_rng(0).normal(size=(4, 2))
    alone = D(nn.Tensor(x[:1])).data[0]
    together = D(nn.Tensor(x)).data[0]
    assert abs(alone - together) > 1e-8
    assert D.num_parameters() == 2 * 8 + 8 + 8 * 6 + 11 + 1
    with pytest.raises(ValueError, match="hidden width"):
        adv.MinibatchCritic([2])


def test_critic_features():
    f = adv.Critic([2, 5, 3, 1], activation="tanh", rng=0)
    x = np.random.default_rng(0).normal(size=(4, 2))
    h = x
    for layer in f.layers[:-1]:
        h = np.tanh(h @ layer.weight.data + layer.bias.data)
    assert np.allclose(f.features(nn.Tensor(x)).data, h)
    assert np.allclose(adv.Critic([2, 1], rng=0).features(nn.Tensor(x)).data, x)


@pytest.mark.parametrize("critic", ["mlp", "minibatch"])
def test_train_gan_with_feature_matching(critic):
    G = adv.mlp_generator(2, hidden=16)
    D = adv.Critic([2, 16, 1], rng=1) if critic == "mlp" else adv.MinibatchCritic([2, 16], rng=1)
    r = adv.train_gan(G, D, adv.mixture_sampler(), 2, steps=60, batch=64,
                      feature_matching=True, snapshot_size=64)  # fmt: skip
    assert np.all(np.isfinite(r.g_losses)) and r.g_losses[-10:].mean() < r.g_losses[:10].mean()


def test_feature_matching_validation():
    G = adv.mlp_generator(2, hidden=4)
    with pytest.raises(ValueError, match="feature matching"):
        adv.train_gan(G, adv.Critic([2, 4, 1]), adv.mixture_sampler(), 2, steps=1,
                      feature_matching=True, unroll=1)  # fmt: skip
    with pytest.raises(ValueError, match="feature matching"):
        adv.train_gan(G, nn.Linear(2, 1), adv.mixture_sampler(), 2, steps=1, feature_matching=True)
