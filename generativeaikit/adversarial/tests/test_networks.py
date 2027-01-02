"""Losses, the critic's double-backprop input gradient, spectral norm and the conv nets."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn


def _t(x, grad=False):
    return nn.Tensor(np.asarray(x, dtype=float), requires_grad=grad)


@given(st.lists(st.floats(-30, 30), min_size=1, max_size=6))
@settings(max_examples=30, deadline=None)
def test_softplus_matches_log1p_exp(xs):
    x = np.array(xs)
    assert np.allclose(adv.softplus(_t(x)).data, np.logaddexp(0, x))


def test_softplus_leaky_relu_and_abs_pass_gradcheck():
    x = _t([-1.3, -0.2, 0.4, 2.0], grad=True)
    for fn in (adv.softplus, adv.leaky_relu, adv.abs_):
        assert nn.gradcheck(fn, [x]).passed


@pytest.mark.parametrize("loss", adv.LOSSES)
def test_losses_match_their_closed_forms(loss):
    real, fake = np.array([1.5, -0.5]), np.array([0.3, -2.0])
    d = adv.discriminator_loss(_t(real), _t(fake), loss).item()
    g = adv.generator_loss(_t(fake), loss, real=_t(real)).item()
    sp = lambda t: np.logaddexp(0, t)  # noqa: E731
    expected = {
        "minimax": (sp(-real).mean() + sp(fake).mean(), -sp(fake).mean()),
        "nonsaturating": (sp(-real).mean() + sp(fake).mean(), sp(-fake).mean()),
        "wasserstein": (fake.mean() - real.mean(), -fake.mean()),
        "hinge": (
            np.maximum(0, 1 - real).mean() + np.maximum(0, 1 + fake).mean(),
            -fake.mean(),
        ),
        "least_squares": (
            ((real - 1) ** 2).mean() / 2 + (fake**2).mean() / 2,
            ((fake - 1) ** 2).mean() / 2,
        ),
        "relativistic": (sp(fake - real).mean(), sp(real - fake).mean()),
    }[loss]
    assert abs(d - expected[0]) < 1e-10 and abs(g - expected[1]) < 1e-10


def test_minimax_generator_gradient_saturates_where_nonsaturating_does_not():
    # Goodfellow et al. (2014), sec. 3: when D confidently rejects fakes (logit -6),
    # log(1 - D) has a vanishing gradient and -log D does not.
    fake = _t([-6.0], grad=True)
    adv.generator_loss(fake, "minimax").backward()
    minimax = abs(fake.grad[0])
    fake = _t([-6.0], grad=True)
    adv.generator_loss(fake, "nonsaturating").backward()
    assert minimax < 0.01 < 0.99 < abs(fake.grad[0])


def test_unknown_loss_is_rejected():
    with pytest.raises(ValueError, match="loss"):
        adv.discriminator_loss(_t([0.0]), _t([0.0]), "kl")
    with pytest.raises(ValueError, match="loss"):
        adv.generator_loss(_t([0.0]), "kl")


def test_power_iteration_converges_to_the_largest_singular_value():
    W = np.random.default_rng(0).normal(size=(6, 4))
    est = adv.power_iteration(W, iterations=50)
    assert abs(est.sigma - np.linalg.svd(W, compute_uv=False)[0]) < 1e-8
    assert np.all(np.diff(est.history) > -1e-12)  # monotone from below
    again = adv.power_iteration(W, iterations=1, u=est.u)
    assert abs(again.sigma - est.sigma) < 1e-8


def test_power_iteration_validates():
    with pytest.raises(ValueError):
        adv.power_iteration(np.ones(3))
    with pytest.raises(ValueError):
        adv.power_iteration(np.ones((2, 2)), iterations=0)
    with pytest.raises(ValueError):
        adv.power_iteration(np.ones((2, 2)), u=np.ones(3))


@pytest.mark.parametrize("activation", adv.ACTIVATIONS)
@pytest.mark.parametrize("sn", [False, True])
def test_input_gradient_matches_finite_differences(activation, sn):
    f = adv.Critic([2, 6, 5, 1], activation=activation, spectral_norm=sn, rng=1)
    f.eval()  # freeze the power iteration so f is a fixed function
    x = np.random.default_rng(2).normal(size=(4, 2))
    g = f.input_gradient(_t(x)).data
    eps = 1e-6
    for j in range(2):
        dx = np.zeros_like(x)
        dx[:, j] = eps
        numeric = (f(_t(x + dx)).data - f(_t(x - dx)).data) / (2 * eps)
        assert np.allclose(g[:, j], numeric, atol=1e-7)


@pytest.mark.parametrize("sn", [False, True])
def test_gradient_penalty_has_correct_parameter_gradients(sn):
    # The double-backprop graph: d/dW of |grad_x f|^2 checked by central differences.
    f = adv.Critic([2, 5, 1], activation="tanh", spectral_norm=sn, rng=3)
    f.eval()
    x = _t(np.random.default_rng(4).normal(size=(3, 2)))
    W1, W2 = f.layers[0].weight, f.layers[1].weight

    def penalty(a, b):
        f.layers[0].weight, f.layers[1].weight = a, b
        g = f.input_gradient(x)
        return (g * g).sum(axis=1)

    assert nn.gradcheck(penalty, [W1, W2]).passed


def test_spectral_norm_makes_every_layer_one_lipschitz():
    f = adv.Critic([2, 16, 16, 1], spectral_norm=True, rng=0)
    for _ in range(30):
        f.power_step()
    for W in f.weights():
        assert abs(np.linalg.svd(W.data, compute_uv=False)[0] - 1) < 1e-6
    x = np.random.default_rng(1).normal(size=(64, 2))
    norms = np.linalg.norm(f.input_gradient(_t(x)).data, axis=1)
    assert norms.max() <= 1 + 1e-6
    assert np.allclose(f.sigmas(), [np.linalg.svd(L.weight.data)[1][0] for L in f.layers])


def test_spectral_norm_forward_advances_the_power_iteration_only_in_training():
    f = adv.Critic([2, 4, 1], spectral_norm=True, rng=0)
    before = [u.copy() for u in f._u]
    f.eval()
    f(_t(np.zeros((1, 2))))
    assert all(np.array_equal(a, b) for a, b in zip(before, f._u, strict=True))
    f.train()
    f(_t(np.zeros((1, 2))))
    assert not all(np.array_equal(a, b) for a, b in zip(before, f._u, strict=True))


def test_critic_validates():
    with pytest.raises(ValueError, match="sizes"):
        adv.Critic([2, 3])
    with pytest.raises(ValueError, match="sizes"):
        adv.Critic([2])
    with pytest.raises(ValueError, match="activation"):
        adv.Critic([2, 1], activation="relu")
    assert isinstance(adv.Critic([2, 1], rng=np.random.default_rng(0)), adv.Critic)


def test_mlp_generator_shape():
    G = adv.mlp_generator(3, data_dim=2, hidden=8, depth=2, rng=0)
    assert G(_t(np.zeros((5, 3)))).shape == (5, 2)


def test_batch_norm_train_and_eval():
    bn = adv.BatchNorm(3, momentum=1.0)
    x = np.random.default_rng(0).normal(2.0, 3.0, size=(32, 3, 2, 2))
    y = bn(_t(x)).data
    assert np.allclose(y.mean(axis=(0, 2, 3)), 0) and np.allclose(
        y.var(axis=(0, 2, 3)), 1, atol=1e-4
    )
    bn.eval()  # momentum 1: running stats are this batch's, so eval reproduces train
    assert np.allclose(bn(_t(x)).data, y)
    bn.train()
    x2 = _t(x[:, :, 0, 0], grad=True)  # (B, C) input
    assert nn.gradcheck(lambda t: adv.BatchNorm(3)(t), [x2]).passed


@pytest.mark.parametrize("size", [4, 8, 16])
def test_conv_networks_round_trip_shapes(size):
    G = adv.ConvGenerator(3, size=size, channels=2, width=4, rng=0)
    img = G(_t(np.random.default_rng(0).normal(size=(2, 3))))
    assert img.shape == (2, 2, size, size) and img.data.min() > 0 and img.data.max() < 1
    D = adv.ConvDiscriminator(size=size, channels=2, width=4, rng=np.random.default_rng(1))
    assert D(img).shape == (2,)
    assert adv.ConvGenerator(3, size=size, batch_norm=False, width=4)(_t(np.zeros((1, 3)))).shape


def test_conv_networks_validate_size():
    with pytest.raises(ValueError, match="size"):
        adv.ConvGenerator(2, size=32)
    with pytest.raises(ValueError, match="size"):
        adv.ConvDiscriminator(size=5)
    with pytest.raises(ValueError):
        adv.BatchNorm(0)


@pytest.mark.parametrize("size", [4, 8])
def test_conv_discriminator_minibatch_std_sees_the_batch(size):
    x = np.random.default_rng(2).random((3, 1, size, size))
    same = np.repeat(x[:1], 3, axis=0)
    for flag in (False, True):
        D = adv.ConvDiscriminator(size=size, width=4, minibatch_std=flag, rng=0)
        varied, collapsed = D(_t(x)).data[0], D(_t(same)).data[0]
        # without the statistic each logit depends on its own image only
        assert np.isclose(varied, collapsed) != flag
    D = adv.ConvDiscriminator(size=size, width=4, minibatch_std=True, rng=0)
    assert nn.gradcheck(lambda t: D(t).sum(), [_t(x, grad=True)]).passed
