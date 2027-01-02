"""The history entries added later: adaptation, codes, encoders, StyleGAN2, augmentation."""

import numpy as np
import pytest

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn


def _tensor(rng, *shape):
    return nn.Tensor(rng.normal(size=shape), requires_grad=True)


# Domain-adversarial training


def test_gradient_reversal_flips_the_feature_gradient_only():
    net = adv.DomainAdversarialNet(2, 3, hidden=8, rng=0)
    x = nn.Tensor(np.random.default_rng(0).normal(size=(6, 2)))
    grads = {}
    for strength in (-1.0, 0.5):  # -1 undoes the reversal
        net.zero_grad()
        net.domain_logits(x, strength).sum().backward()
        grads[strength] = [
            [p.grad.copy() for p in part.parameters()] for part in (net.extractor, net.domain_head)
        ]
    for plain, flipped in zip(grads[-1.0][0], grads[0.5][0], strict=True):
        assert np.allclose(flipped, -0.5 * plain, rtol=1e-6, atol=1e-12)
    for plain, same in zip(grads[-1.0][1], grads[0.5][1], strict=True):
        assert np.allclose(same, plain, rtol=1e-6, atol=1e-12)


def test_reversal_schedule_matches_the_paper():
    assert np.isclose(adv.reversal_schedule(0.0), 0.0, atol=1e-12)
    assert np.isclose(adv.reversal_schedule(0.5), 2 / (1 + np.exp(-5)) - 1, rtol=1e-6)


def test_domain_adversarial_training_learns_the_source():
    rng = np.random.default_rng(0)
    y = rng.integers(2, size=200)
    x = rng.normal(size=(200, 2)) * 0.3 + np.column_stack([2.0 * y, np.zeros(200)])
    fit = adv.train_domain_adversarial(x, y, x + 0.1, steps=150, hidden=16)
    assert fit.label_losses.shape == fit.domain_losses.shape == (150,)
    assert np.mean(fit.predict(x) == y) > 0.95


@pytest.mark.parametrize(
    "x, y, target, match",
    [
        (np.zeros((4, 2)), np.zeros(3), np.zeros((4, 2)), "same length"),
        (np.zeros((4, 2)), np.zeros(4), np.zeros((4, 3)), "must be"),
    ],
)
def test_domain_adversarial_rejects_bad_shapes(x, y, target, match):
    with pytest.raises(ValueError, match=match):
        adv.train_domain_adversarial(x, y, target, steps=1)


# InfoGAN and BiGAN


def test_information_bound_is_log_k_minus_the_cross_entropy():
    rng = np.random.default_rng(0)
    logits, codes = rng.normal(size=(7, 5)), rng.integers(5, size=7)
    log_q = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    expected = np.log(5) + log_q[np.arange(7), codes].mean()
    got = adv.information_bound(nn.Tensor(logits), codes).item()
    assert np.isclose(got, expected, rtol=1e-6)


def test_code_information_limits():
    codes = np.arange(12) % 4
    assert np.isclose(adv.code_information(codes, codes), np.log(4), rtol=1e-6)
    assert np.isclose(adv.code_information(codes, codes // 2), np.log(2), rtol=1e-6)
    assert np.isclose(adv.code_information(codes, np.zeros(12, int)), 0.0, atol=1e-12)
    with pytest.raises(ValueError, match="non-empty"):
        adv.code_information([0, 1], [0])


def test_infogan_weight_zero_leaves_the_generator_alone():
    def run(weight, recognizer_seed):
        G, D = adv.mlp_generator(2 + 4, hidden=8, rng=0), adv.Critic([2, 8, 1], rng=1)
        Q = nn.MLP([2, 8, 4], "relu", rng=recognizer_seed)
        return adv.train_infogan(
            G, D, Q, adv.mixture_sampler(4), 2, 4, weight=weight, steps=5, sample_size=8
        )

    # With weight 0 the recognizer cannot influence the samples; with weight 1 it does.
    assert np.allclose(run(0.0, 2).samples, run(0.0, 3).samples, rtol=1e-6)
    assert not np.allclose(run(1.0, 2).samples, run(1.0, 3).samples, rtol=1e-6)


def test_bigan_learning_rate_of_the_discriminator():
    def run(lr_d):
        G, E = nn.MLP([1, 8, 2], "relu", rng=0), nn.MLP([2, 8, 1], "relu", rng=1)
        D = adv.Critic([3, 8, 1], rng=2)
        return adv.train_bigan(
            G, E, D, lambda r, n: r.normal(size=(n, 2)), 1, steps=4, batch=8, lr=1e-3, lr_d=lr_d
        )

    default, same, faster = run(None), run(1e-3), run(1e-2)
    assert default.d_losses.shape == default.ge_losses.shape == (4,)
    assert np.allclose(default.d_losses, same.d_losses, rtol=1e-6)
    assert not np.allclose(default.d_losses, faster.d_losses, rtol=1e-6)


# Projection discriminator and self-attention


def test_projection_discriminator_matches_its_formula():
    rng = np.random.default_rng(0)
    D = adv.ProjectionDiscriminator([2, 6, 4], num_classes=3, rng=0)
    x, y = rng.normal(size=(5, 2)), np.array([0, 1, 2, 1, 0])
    out = D(nn.Tensor(np.hstack([x, np.eye(3)[y]]))).data
    phi = D.features(nn.Tensor(x))
    v = D.embedding(nn.Tensor(np.eye(3)[y])).data
    assert np.allclose(out, np.sum(v * phi.data, axis=1) + D.psi(phi).data[:, 0], rtol=1e-6)
    with pytest.raises(ValueError, match="sizes"):
        adv.ProjectionDiscriminator([2], num_classes=3)


def test_self_attention_starts_as_the_identity_and_ignores_order():
    rng = np.random.default_rng(0)
    layer = adv.SelfAttention2d(8, rng=0)
    x = rng.normal(size=(2, 8, 3, 3))
    assert np.allclose(layer(nn.Tensor(x)).data, x, rtol=1e-6)
    assert np.allclose(layer.attention(nn.Tensor(x)).data.sum(axis=-1), 1.0, rtol=1e-6)
    layer = adv.SelfAttention2d(8, reduced=4, rng=0)
    layer.gamma.data[:] = 0.7
    order = rng.permutation(9)
    shuffled = x.reshape(2, 8, 9)[:, :, order].reshape(x.shape)
    out = layer(nn.Tensor(x)).data.reshape(2, 8, 9)[:, :, order]
    assert np.allclose(layer(nn.Tensor(shuffled)).data.reshape(2, 8, 9), out, rtol=1e-6)


# StyleGAN2


@pytest.mark.parametrize("demodulate", [True, False])
def test_modulated_convolution_equals_one_kernel_per_image(demodulate):
    rng = np.random.default_rng(0)
    x, weight, style = (_tensor(rng, *s) for s in ((2, 3, 5, 5), (4, 3, 3, 3), (2, 3)))
    out = adv.modulated_conv2d(x, weight, style, demodulate=demodulate)
    for i in range(2):
        kernel = weight.data * style.data[i][None, :, None, None]
        if demodulate:
            kernel = kernel / np.sqrt((kernel**2).sum(axis=(1, 2, 3), keepdims=True) + 1e-8)
        conv = nn.Conv2d(3, 4, 3, padding=1, bias=False, rng=0)
        conv.weight = nn.Tensor(kernel)
        assert np.allclose(out.data[i], conv(nn.Tensor(x.data[i : i + 1])).data[0], rtol=1e-6)
    out.sum().backward()
    assert all(t.grad is not None and np.any(t.grad) for t in (x, weight, style))


def test_modulated_convolution_rejects_bad_shapes():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="odd"):
        adv.modulated_conv2d(_tensor(rng, 1, 3, 4, 4), _tensor(rng, 4, 3, 2, 2), _tensor(rng, 1, 3))
    with pytest.raises(ValueError, match="agree"):
        adv.modulated_conv2d(_tensor(rng, 1, 3, 4, 4), _tensor(rng, 4, 3, 3, 3), _tensor(rng, 1, 2))


@pytest.mark.parametrize("size", [4, 8, 16])
def test_style_generator2_shapes_and_per_layer_styles(size):
    G = adv.StyleGenerator2(4, 4, size=size, width=4, rng=0)
    z = np.random.default_rng(0).normal(size=(3, 4))
    assert G(nn.Tensor(z)).shape == (3, 1, size, size)
    one = G.synthesize(nn.Tensor(z)).data
    stacked = np.repeat(z[:, None], G.num_styles, axis=1)
    assert np.allclose(G.synthesize(nn.Tensor(stacked)).data, one, rtol=1e-6)


def test_style_generator2_rejects_other_sizes():
    with pytest.raises(ValueError, match="size"):
        adv.StyleGenerator2(4, 4, size=6)


def test_path_length_penalty_gradient_matches_the_linear_closed_form():
    # For g(w) = w M the lengths are |M y| whatever w, so the gradient of
    # mean (|M y| - a)^2 in M can be checked by differences of `path_lengths`.
    rng = np.random.default_rng(0)
    M = _tensor(rng, 3, 16)
    w = rng.normal(size=(5, 3))

    def synthesize(v):
        return (v @ M).reshape(-1, 1, 4, 4)

    penalty, lengths = adv.path_length_penalty(synthesize, w, 0.5, rng=1)
    assert np.allclose(lengths, adv.path_lengths(synthesize, w, rng=1), rtol=1e-6)
    assert np.isclose(penalty.item(), np.mean((lengths - 0.5) ** 2), rtol=1e-6)
    M.grad = None
    penalty.backward()
    grad, eps = M.grad.copy(), 1e-5
    for index in ((0, 0), (1, 7), (2, 15)):
        values = []
        for sign in (1, -1):
            M.data[index] += sign * eps
            shifted = adv.path_lengths(synthesize, w, rng=1)
            values.append(np.mean((shifted - 0.5) ** 2))
            M.data[index] -= sign * eps
        assert np.isclose(grad[index], (values[0] - values[1]) / (2 * eps), rtol=1e-5)
    with pytest.raises(ValueError, match="eps"):
        adv.path_length_penalty(synthesize, w, 0.5, eps=0.0)


# Augmentation


def test_diff_augment_operations():
    x = np.random.default_rng(0).normal(size=(50, 2, 8, 8))

    def apply(policy, p=1.0):
        return adv.diff_augment(nn.Tensor(x), np.random.default_rng(1), (policy,), p).data

    shift = apply("brightness") - x
    assert np.allclose(shift, shift[:, :1, :1, :1]) and np.abs(shift).max() <= 0.5
    moved = apply("translation")
    for before, after in zip(x, moved, strict=True):
        candidates = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                padded = np.pad(before, ((0, 0), (1, 1), (1, 1)))
                candidates.append(padded[:, 1 - dy : 9 - dy, 1 - dx : 9 - dx])
        assert any(np.allclose(after, c) for c in candidates)
    assert np.all((apply("cutout") == 0).sum(axis=(2, 3)) == 16)
    for policy in adv.AUGMENTATIONS:
        assert np.allclose(apply(policy, p=0.0), x)


def test_diff_augment_passes_gradients():
    x = nn.Tensor(np.ones((4, 1, 8, 8)), requires_grad=True)
    out = adv.diff_augment(x, np.random.default_rng(0), ("cutout",))
    out.sum().backward()
    assert np.allclose(x.grad, out.data)


def test_diff_augment_and_rotation_mixing_reject_bad_arguments():
    x, rng = nn.Tensor(np.zeros((1, 1, 8, 8))), np.random.default_rng(0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        adv.diff_augment(x, rng, p=1.5)
    with pytest.raises(ValueError, match="policy"):
        adv.diff_augment(x, rng, ("zoom",))
    with pytest.raises(ValueError, match="between 0 and 1"):
        adv.rotation_mixing(-0.1)


def test_adaptive_augment_follows_the_overfitting():
    ada = adv.AdaptiveAugment(target=0.6, rate=0.1, p_max=0.25, smoothing=0.5)
    for _ in range(4):
        ada.update(np.ones(8))
    assert np.allclose(ada.p_history, [0.1, 0.2, 0.25, 0.25])
    ada.update(-np.ones(8))  # smoothed sign: 0.5 * 1 - 0.5 = 0, below the target
    assert np.allclose(ada.r_history[-1], 0.0, atol=1e-12) and np.isclose(ada.p, 0.15)


def test_rotation_mixing_eigenvalues():
    M = adv.rotation_mixing(0.3)
    assert np.allclose(np.linalg.eigvalsh(M), [0.7, 0.7, 0.7, 1.0], rtol=1e-6)
    assert np.allclose(M.sum(axis=0), 1.0, rtol=1e-6)


class _Images(nn.Module):
    """A linear map reshaped to images, or from images to a logit."""

    def __init__(self, sizes, rng):
        super().__init__()
        self.layer = nn.Linear(*sizes, rng=rng)

    def forward(self, x):
        out = self.layer(x.reshape(x.shape[0], -1))
        return out.reshape(-1) if out.shape[1] == 1 else out.reshape(-1, 1, 8, 8)


def test_train_gan_augments_real_and_generated_batches():
    def train(augment):
        G, D = _Images((2, 64), rng=0), _Images((64, 1), rng=1)
        return adv.train_gan(
            G, D, lambda r, n: r.normal(size=(n, 1, 8, 8)), 2, steps=3, batch=4, augment=augment
        )

    seen = []

    def spy(x, rng):
        seen.append(x.shape)
        return adv.diff_augment(x, rng)

    train(spy)
    assert seen == [(4, 1, 8, 8)] * 9  # real and fake for D, fake for G, each step
    ada = adv.AdaptiveAugment()
    train(ada)
    assert len(ada.p_history) == len(ada.r_history) == 3


def test_train_gan_rejects_augment_with_a_penalty():
    G, D = adv.mlp_generator(2, hidden=4, rng=0), adv.Critic([2, 4, 1], rng=1)
    with pytest.raises(ValueError, match="augment needs"):
        adv.train_gan(G, D, adv.mixture_sampler(4), 2, steps=1, r1=1.0, augment=lambda x, rng: x)


# Look-ahead updates


@pytest.mark.parametrize("h", [0.1, 0.5])
def test_look_ahead_rules_match_their_recursions(h):
    options = {"a": 0.0, "b": 1.0, "c": 0.0, "lr": h}
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    run = adv.quadratic_game(1.0, 1.0, steps=40, method="extragradient", **options)
    factor = run.distance[1:] / run.distance[:-1]
    assert np.allclose(factor, np.sqrt(1 - h**2 + h**4), rtol=1e-6)
    run = adv.quadratic_game(1.0, 1.0, steps=40, method="optimistic", **options)
    u = previous = np.ones(2)
    for _ in range(40):
        u, previous = u + 2 * h * J @ u - h * J @ previous, u
    assert np.isclose(run.distance[-1], np.linalg.norm(u), rtol=1e-6)


# The relativistic loss


def test_relativistic_loss_ignores_a_constant_added_to_the_critic():
    rng = np.random.default_rng(0)
    real, fake = rng.normal(size=8), rng.normal(size=8)
    t = nn.Tensor
    for shift in (-3.0, 7.0):
        d = adv.discriminator_loss(t(real + shift), t(fake + shift), "relativistic").item()
        g = adv.generator_loss(t(fake + shift), "relativistic", real=t(real + shift)).item()
        assert np.isclose(d, np.logaddexp(0, fake - real).mean(), rtol=1e-6)
        assert np.isclose(g, np.logaddexp(0, real - fake).mean(), rtol=1e-6)


def test_relativistic_loss_needs_paired_real_outputs():
    with pytest.raises(ValueError, match="needs the real outputs"):
        adv.generator_loss(nn.Tensor(np.zeros(2)), "relativistic")
    with pytest.raises(ValueError, match="equal shape"):
        adv.discriminator_loss(nn.Tensor(np.zeros(2)), nn.Tensor(np.zeros(3)), "relativistic")


def test_log_density_ratio_is_the_stationary_relativistic_critic():
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.3, 0.6])
    c = np.log(p / q)
    # d/dc of sum_ij p_i q_j softplus(c_j - c_i)
    pull = p[:, None] * q / (1 + np.exp(c[:, None] - c))
    assert np.allclose(pull.sum(axis=0) - pull.sum(axis=1), 0.0, atol=1e-12)


def test_train_gan_runs_the_relativistic_loss_with_both_penalties():
    def run(r2):
        G = adv.mlp_generator(2, hidden=8, rng=0)
        D = adv.Critic([2, 8, 1], rng=1)
        options = {"loss": "relativistic", "steps": 5, "r1": 0.1, "seed": 0}
        adv.train_gan(G, D, adv.mixture_sampler(4), 2, r2=r2, **options)
        return np.concatenate([w.data.ravel() for w in D.parameters()])

    without, with_r2 = run(0.0), run(1.0)
    assert np.isfinite(with_r2).all() and not np.allclose(without, with_r2, rtol=1e-6)


# Adversarial imitation


def _task(size=4):
    P, reward = adv.gridworld(size), np.zeros((size**2, 4))
    reward[-1] = 1.0
    return P, reward


def test_gridworld_slips_and_stops_at_walls():
    P = adv.gridworld(3, slip=0.4)
    assert np.allclose(P.sum(axis=2), 1.0, rtol=1e-6)
    assert np.isclose(P[4, 0, 1], 0.7, rtol=1e-6) and np.isclose(P[4, 0, 7], 0.1, rtol=1e-6)
    assert np.isclose(P[0, 0, 0], 0.8, rtol=1e-6)  # up, or a slip to up or left


def test_occupancy_satisfies_the_flow_equation():
    P, _ = _task()
    pi = np.random.default_rng(0).dirichlet(np.ones(4), size=16)
    rho = adv.occupancy(pi, P, start=5, discount=0.9)
    inflow = 0.9 * np.einsum("sa,sat->t", rho, P)
    inflow[5] += 0.1
    assert np.isclose(rho.sum(), 1.0, rtol=1e-6)
    assert np.allclose(rho.sum(axis=1), inflow, rtol=1e-6)
    assert np.allclose(rho / rho.sum(axis=1, keepdims=True), pi, rtol=1e-6)


def test_optimal_policy_beats_every_one_state_deviation():
    P, reward = _task(3)
    best = adv.optimal_policy(reward, P)
    value = (adv.occupancy(best, P) * reward).sum()
    for s in range(9):
        for a in range(4):
            other = best.copy()
            other[s] = np.eye(4)[a]
            assert (adv.occupancy(other, P) * reward).sum() <= value + 1e-12


def test_demonstrations_approach_the_occupancy():
    P, reward = _task(3)
    expert = adv.optimal_policy(reward, P)
    seen = adv.demonstrations(expert, P, episodes=400, length=100, seed=0)
    assert np.abs(seen - adv.occupancy(expert, P)).sum() < 0.05


def test_gail_recovers_the_expert_from_its_occupancy():
    P, reward = _task()
    target = adv.occupancy(adv.optimal_policy(reward, P), P)
    fit = adv.train_gail(target, P)
    assert fit.divergences.shape == (301,) and fit.divergences[-1] < 1e-3
    assert np.allclose(fit.occupancy, adv.occupancy(fit.policy, P), rtol=1e-6)
    assert (fit.occupancy * reward).sum() > 0.99 * (target * reward).sum()


def test_gail_beats_cloning_on_one_demonstration():
    P, reward = _task(6)
    expert = adv.optimal_policy(reward, P)
    score = lambda pi: (adv.occupancy(pi, P) * reward).sum()  # noqa: E731
    cloned, gail = [], []
    for seed in range(5):
        seen = adv.demonstrations(expert, P, episodes=1, seed=seed)
        cloned.append(score(adv.behavior_cloning(seen)))
        gail.append(score(adv.train_gail(seen, P).policy))
    assert np.mean(gail) > 1.2 * np.mean(cloned)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda P, pi: adv.gridworld(1), "size"),
        (lambda P, pi: adv.gridworld(3, slip=1.5), "slip"),
        (lambda P, pi: adv.occupancy(pi, P[:, :, :2]), "states, actions, states"),
        (lambda P, pi: adv.occupancy(pi, 2 * P), "transitions must sum"),
        (lambda P, pi: adv.occupancy(2 * pi, P), "policy must sum"),
        (lambda P, pi: adv.occupancy(pi, P, start=4), "start"),
        (lambda P, pi: adv.occupancy(pi, P, discount=1.0), "discount"),
        (lambda P, pi: adv.demonstrations(pi, P, 1, start=4), "start"),
        (lambda P, pi: adv.demonstrations(pi, P, 0), "episodes"),
        (lambda P, pi: adv.behavior_cloning(-pi), "non-negative"),
        (lambda P, pi: adv.train_gail(pi, P), "sum to 1"),
        (lambda P, pi: adv.train_gail(pi / 4, P, start=4), "start"),
        (lambda P, pi: adv.train_gail(pi / 4, P, lr=0.0), "lr"),
    ],
)
def test_imitation_rejects_bad_input(call, match):
    with pytest.raises(ValueError, match=match):
        call(adv.gridworld(2), np.full((4, 4), 0.25))


def test_gail_divergence_stays_finite_when_actions_die_out():
    P, reward = adv.gridworld(8, slip=0.0), np.zeros((64, 4))
    reward[-1] = 1.0
    expert = adv.optimal_policy(reward, P)
    fit = adv.train_gail(adv.demonstrations(expert, P, 1, seed=0), P)
    assert np.isfinite(fit.divergences).all()
