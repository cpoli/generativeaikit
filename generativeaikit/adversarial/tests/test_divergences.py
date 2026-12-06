"""f-divergences and their variational bounds, and the Wasserstein distance."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn

pos = st.floats(0.05, 20)


@pytest.mark.parametrize("name", adv.F_DIVERGENCES)
@given(u=pos, v=st.floats(-4, 4))
@settings(max_examples=25, deadline=None)
def test_fenchel_young_inequality_with_equality_at_the_derivative(name, u, v):
    # f*(t) >= t u - f(u) for every t in dom f*, with equality at t = f'(u).
    t = adv.output_activation(np.array([v]), name)
    assert adv.conjugate(t, name)[0] >= t[0] * u - adv.f_generator(np.array([u]), name)[0] - 1e-9
    h = 1e-6
    du = (adv.f_generator(np.array([u + h]), name) - adv.f_generator(np.array([u - h]), name)) / (
        2 * h
    )
    gap = adv.conjugate(du, name) - (du * u - adv.f_generator(np.array([u]), name))
    assert abs(gap[0]) < 1e-5


def test_known_f_divergences_between_discrete_distributions():
    p, q = np.array([0.2, 0.8]), np.array([0.5, 0.5])
    kl = np.sum(p * np.log(p / q))
    assert abs(adv.f_divergence(p, q, "kl") - kl) < 1e-12
    assert abs(adv.f_divergence(p, q, "reverse_kl") - np.sum(q * np.log(q / p))) < 1e-12
    assert abs(adv.f_divergence(p, q, "pearson") - np.sum((p - q) ** 2 / q)) < 1e-12
    hel = np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)
    assert abs(adv.f_divergence(p, q, "hellinger") - hel) < 1e-12
    assert abs(adv.f_divergence(p, q, "jensen_shannon") - adv.jensen_shannon(p, q)) < 1e-12
    gan = 2 * adv.jensen_shannon(p, q) - np.log(4)
    assert abs(adv.f_divergence(p, q, "gan") - gan) < 1e-12


@pytest.mark.parametrize("name", adv.F_DIVERGENCES)
def test_the_bound_is_tight_at_the_optimal_critic(name):
    # T* = f'(p / q): the variational bound equals D_f(P || Q) (Nguyen et al. 2010).
    p, q = np.array([0.1, 0.3, 0.6]), np.array([0.4, 0.4, 0.2])
    h = 1e-6
    r = p / q
    t = (adv.f_generator(r + h, name) - adv.f_generator(r - h, name)) / (2 * h)
    v = adv.inverse_activation(t, name)
    assert np.allclose(adv.output_activation(v, name), t)
    bound = np.sum(p * t) - np.sum(q * adv.conjugate(t, name))
    assert abs(bound - adv.f_divergence(p, q, name)) < 1e-6
    # the Tensor form agrees with the NumPy one, sample by sample
    tensor = adv.variational_bound(nn.Tensor(v), nn.Tensor(v), name).item()
    assert abs(tensor - np.mean(t - adv.conjugate(t, name))) < 1e-10


def test_estimate_kl_between_gaussians():
    # KL(N(1, 1) || N(0, 1)) = 1/2
    est = adv.estimate_divergence(
        lambda rng, b: rng.normal(1.0, 1.0, (b, 1)),
        lambda rng, b: rng.normal(0.0, 1.0, (b, 1)),
        "kl", steps=300, hidden=8, lr=2e-2,
    )  # fmt: skip
    assert abs(est.estimate - 0.5) < 0.1 and est.history.shape == (300,)


def test_unknown_divergence_is_rejected():
    for fn in (adv.f_generator, adv.conjugate, adv.output_activation, adv.inverse_activation):
        with pytest.raises(ValueError, match="divergence"):
            fn(np.ones(1), "chi")
    with pytest.raises(ValueError, match="divergence"):
        adv.variational_bound(nn.Tensor([0.0]), nn.Tensor([0.0]), "chi")
    with pytest.raises(ValueError, match="divergence"):
        adv.f_divergence([1.0], [1.0], "chi")


@given(st.lists(st.floats(-5, 5), min_size=1, max_size=20), st.floats(-3, 3))
@settings(max_examples=30, deadline=None)
def test_wasserstein_1d_of_a_shift_is_the_shift(xs, shift):
    a = np.array(xs)
    assert abs(adv.wasserstein_1d(a, a + shift) - abs(shift)) < 1e-9
    b = np.random.default_rng(len(xs)).permutation(a)
    assert adv.wasserstein_1d(a, b) < 1e-12  # order does not matter


def test_wasserstein_1d_validates_sizes():
    with pytest.raises(ValueError, match="sizes"):
        adv.wasserstein_1d(np.ones(3), np.ones(4))


def test_parallel_lines():
    theta = np.array([-1.0, -0.25, 0.0, 0.5])
    r = adv.parallel_lines(theta)
    assert np.allclose(r.wasserstein, np.abs(theta))
    assert np.allclose(r.jensen_shannon, [np.log(2), np.log(2), 0, np.log(2)])
    assert np.isinf(r.kl[[0, 1, 3]]).all() and r.kl[2] == 0
    assert np.allclose(r.total_variation, [1, 1, 0, 1])


@pytest.mark.parametrize("constraint", ["gradient_penalty", "weight_clip"])
def test_critic_estimates_the_wasserstein_distance(constraint):
    est = adv.estimate_wasserstein(
        lambda rng, b: rng.normal(2.0, 1.0, (b, 1)),
        lambda rng, b: rng.normal(0.0, 1.0, (b, 1)),
        steps=200, constraint=constraint, hidden=16,
    )  # fmt: skip
    # A clipped critic is only K-Lipschitz for an unknown K: check the sign and growth
    # after the first clip (history[0] is measured with unclipped weights).
    if constraint == "gradient_penalty":
        assert abs(est.estimate - 2.0) < 0.3
    else:
        assert est.estimate > 0 and est.history[-1] > est.history[1]
    with pytest.raises(ValueError, match="constraint"):
        adv.estimate_wasserstein(lambda r, b: np.zeros((b, 1)), lambda r, b: np.zeros((b, 1)),
                                 steps=1, constraint="none")  # fmt: skip
