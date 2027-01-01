"""Online and offline alignment losses against hand computations on 2-token toys."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.alignment import (
    clip_fraction,
    dpo_loss,
    grpo_advantages,
    grpo_loss,
    implicit_reward,
    ipo_loss,
    kl_optimal_policy,
    kl_penalized_rewards,
    kto_loss,
    kto_reference_point,
    log_sigmoid,
    orpo_loss,
    ppo_loss,
    reinforce_loss,
    returns_to_go,
    self_distilled_advantages,
    simpo_loss,
    whiten,
)


def T(x, grad=True):
    return nn.Tensor(np.asarray(x, dtype=np.float64), requires_grad=grad)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


# --- direct preference losses ------------------------------------------------------------


def test_log_sigmoid_is_stable_and_differentiable():
    out = log_sigmoid(T([-1000.0, 0.0, 1000.0])).data
    assert np.allclose(out, [-1000.0, np.log(0.5), 0.0])
    assert nn.gradcheck(log_sigmoid, [T([-2.0, 0.3, 4.0])]).passed


def test_dpo_hand_computation():
    # h = (-1 + 1.5) - (-2 + 1.5) = 1, so L = -log sigmoid(beta h) = log(1 + e^{-0.5})
    c, r = T([-1.0]), T([-2.0])
    loss = dpo_loss(c, r, [-1.5], [-1.5], beta=0.5)
    assert abs(loss.item() - np.log1p(np.exp(-0.5))) < 1e-12
    loss.backward()
    g = -0.5 * (1 - sig(0.5))
    assert np.allclose(c.grad, [g]) and np.allclose(r.grad, [-g])


def test_dpo_is_bradley_terry_on_implicit_reward():
    c, r, rc, rr = T([-1.0, -3.0]), T([-2.0, -1.0]), [-1.2, -2.0], [-1.7, -1.5]
    w = implicit_reward(c.data, rc, 0.3) - implicit_reward(r.data, rr, 0.3)
    assert abs(dpo_loss(c, r, rc, rr, 0.3).item() + np.mean(np.log(sig(w)))) < 1e-12
    assert nn.gradcheck(lambda a, b: dpo_loss(a, b, rc, rr, 0.3), [c, r]).passed


def test_ipo_hand_computation_and_finite_target():
    c, r = T([-1.0]), T([-2.0])
    assert abs(ipo_loss(c, r, [-1.5], [-1.5], tau=0.25).item() - 1.0) < 1e-12  # (1 - 2)^2
    # the minimum sits at the margin 1 / (2 tau), not at infinity
    assert abs(ipo_loss(T([1.0]), T([-1.0]), [0.0], [0.0], tau=0.25).item()) < 1e-12
    assert nn.gradcheck(lambda a, b: ipo_loss(a, b, [0.1], [0.2], 0.5), [c, r]).passed


def test_kto_hand_computation():
    # r = [0.5, -0.5]; both values are sigmoid(0.25), so L = 1 - sigmoid(0.25)
    p = T([-1.0, -2.0])
    loss = kto_loss(p, [-1.5, -1.5], [True, False], beta=0.5)
    assert abs(loss.item() - (1 - sig(0.25))) < 1e-12
    weighted = kto_loss(p, [-1.5, -1.5], [True, False], 0.5, z0=0.5, lambda_d=2.0)
    assert abs(weighted.item() - ((2 - 2 * sig(0.0)) + (1 - sig(0.5))) / 2) < 1e-12
    assert nn.gradcheck(lambda x: kto_loss(x, [-1.5, -1.0], [True, False], 0.5, 0.1), [p]).passed


def test_orpo_hand_computation():
    c, r = T(np.log([0.6])), T(np.log([0.2]))  # odds 1.5 and 0.25, ratio 6
    want = -np.log(0.6) + 0.5 * np.log(7 / 6)
    assert np.isclose(orpo_loss(c, r, weight=0.5).item(), want, rtol=1e-6)


def test_simpo_hand_computation():
    c, r = T(np.log([0.6])), T(np.log([0.2]))
    want = -np.log(sig(2.0 * np.log(3.0) - 0.5))
    assert np.isclose(simpo_loss(c, r, beta=2.0, gamma=0.5).item(), want, rtol=1e-6)


def test_kto_reference_point():
    assert kto_reference_point([-1.0, -3.0], [-2.0, -2.0]) == 0.0
    assert abs(kto_reference_point([-1.0, -1.0], [-2.0, -1.5]) - 0.75) < 1e-12


def test_kl_optimal_policy_limits():
    ref = np.array([[0.7, 0.3, 0.0]])
    r = np.array([[0.0, 1.0, 5.0]])
    assert np.allclose(kl_optimal_policy(ref, r, 1e6), ref)
    assert np.allclose(kl_optimal_policy(ref, r, 1e-3), [[0.0, 1.0, 0.0]])  # support stays


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (dpo_loss, (T([0.0]), T([0.0]), [0.0], [0.0], 0.0)),
        (ipo_loss, (T([0.0]), T([0.0]), [0.0], [0.0], 0.0)),
        (dpo_loss, (T([0.0]), T([0.0, 1.0]), [0.0], [0.0])),
        (kto_loss, (T([0.0]), [0.0], [True], 0.0)),
        (kto_loss, (T([0.0]), [0.0], [True, False])),
        (kl_optimal_policy, ([1.0], [0.0], 0.0)),
        (orpo_loss, (T([-1.0]), T([-1.0]), -0.1)),
        (simpo_loss, (T([-1.0]), T([-1.0]), 0.0)),
    ],
)
def test_direct_failures(fn, args):
    with pytest.raises(ValueError):
        fn(*args)


# --- policy-gradient losses --------------------------------------------------------------


def test_reinforce_hand_computation():
    logp = T([[-0.3, -0.7]])
    loss = reinforce_loss(logp, [[0, 1]], [2.0])
    assert abs(loss.item() - 1.4) < 1e-12
    loss.backward()
    assert np.allclose(logp.grad, [[0.0, -2.0]])


def test_ppo_hand_computation_positive_advantage():
    # rho = [1.5, 0.5], A = 1: min(1.5, 1.2) = 1.2 (clipped, no gradient), min(0.5, 0.8) = 0.5
    logp = T([[np.log(1.5), np.log(0.5)]])
    loss = ppo_loss(logp, [[0.0, 0.0]], [1.0], [[1, 1]], clip=0.2)
    assert abs(loss.item() + 0.85) < 1e-12
    loss.backward()
    assert np.allclose(logp.grad, [[0.0, -0.25]])
    assert abs(clip_fraction(logp.data, [[0.0, 0.0]], [1.0], [[1, 1]], 0.2) - 0.5) < 1e-12


def test_ppo_hand_computation_negative_advantage():
    # A = -1: min(-1.5, -1.2) = -1.5 unclipped, min(-0.5, -0.8) = -0.8 clipped
    logp = T([[np.log(1.5), np.log(0.5)]])
    loss = ppo_loss(logp, [[0.0, 0.0]], [[-1.0, -1.0]], [[1, 1]], clip=0.2)
    assert abs(loss.item() - 1.15) < 1e-12
    loss.backward()
    assert np.allclose(logp.grad, [[0.75, 0.0]])


def test_ppo_gradcheck_away_from_the_clip():
    old = np.array([[-0.5, -1.0], [-0.2, -0.4]])
    lp = T(old + 0.05)
    assert nn.gradcheck(lambda x: ppo_loss(x, old, [1.0, -0.5], [[1, 1], [0, 1]]), [lp]).passed


def test_grpo_hand_computation_per_response_normalization():
    # rho = 1; responses of length 2 and 1 count equally: per = [1, -1], mean 0
    logp = T([[-0.1, -0.2], [-0.3, 0.0]])
    mask = [[1, 1], [1, 0]]
    assert abs(grpo_loss(logp, logp.data, None, [1.0, -1.0], mask).item()) < 1e-12
    # k3 KL with q = log 2 everywhere: e^q - q - 1 = 1 - log 2 per token
    ref = logp.data + np.log(2.0)
    loss = grpo_loss(logp, logp.data, ref, [1.0, -1.0], mask, beta=0.1)
    assert abs(loss.item() - 0.1 * (1 - np.log(2.0))) < 1e-12
    same = grpo_loss(logp, logp.data, ref, [1.0, -1.0], mask, beta=0.0)
    assert abs(same.item()) < 1e-12
    assert nn.gradcheck(
        lambda x: grpo_loss(x, logp.data, ref, [1.0, -1.0], mask, 0.2, 0.1), [logp]
    ).passed


def test_grpo_advantages():
    assert np.allclose(grpo_advantages([1.0, 0.0, 2.0, 2.0], 2), [1.0, -1.0, 0.0, 0.0])
    a = grpo_advantages(np.arange(6.0), 3)
    assert np.allclose(a.reshape(2, 3).mean(axis=1), 0.0)
    for group in (0, 4):
        with pytest.raises(ValueError):
            grpo_advantages(np.arange(6.0), group)


def test_self_distilled_advantages():
    a, stu, mask = [1.0, -1.0], [[-1.0, -1.0], [-1.0, -1.0]], [[1, 1], [1, 0]]
    teacher = [[0.0, -1.05], [0.0, 0.0]]
    out = self_distilled_advantages(a, stu, teacher, mask, lam=1.0)
    # correct row: w = [e, e^-0.05] -> clipped [1.2, 0.951]; wrong row: w = e^-1 -> 0.8
    assert np.allclose(out, [[1.2, np.exp(-0.05)], [-0.8, 0.0]])
    half = self_distilled_advantages(a, stu, teacher, mask, lam=0.5)
    assert np.allclose(half, [[1.1, 0.5 + 0.5 * np.exp(-0.05)], [-0.9, 0.0]])
    assert np.allclose(self_distilled_advantages(a, stu, teacher, mask, lam=0.0), [[1, 1], [-1, 0]])
    with pytest.raises(ValueError):
        self_distilled_advantages(a, stu, teacher, mask, lam=1.5)


def test_whiten_kl_rewards_returns():
    assert np.allclose(whiten([1.0, 3.0]), [-1.0, 1.0], atol=1e-6)
    w = whiten([[1.0, 9.0], [3.0, 0.0]], [[1, 0], [1, 0]])
    assert np.allclose(w, [[-1.0, 0.0], [1.0, 0.0]], atol=1e-6)
    r = kl_penalized_rewards(
        [2.0, 1.0],
        [[0.0, -1.0, 0.0], [0.0, -1.0, -1.0]],
        [[0.0, -2.0, 0.0], [0.0, -1.0, -3.0]],
        [[0, 1, 0], [0, 1, 1]],
        0.5,
    )
    assert np.allclose(r, [[0.0, 1.5, 0.0], [0.0, 0.0, 0.0]])
    g = returns_to_go([[1.0, 2.0, 3.0], [5.0, 1.0, 1.0]], [[1, 1, 1], [0, 1, 1]], gamma=0.5)
    assert np.allclose(g, [[2.75, 3.5, 3.0], [0.0, 1.5, 1.0]])


@pytest.mark.parametrize(
    ("mask", "clip"),
    [([[1, 1, 1]], 0.2), ([[0, 0], [1, 0]], 0.2), ([[1, 1], [1, 1]], 0.0)],
)
def test_policy_gradient_failures(mask, clip):
    logp = T([[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError):
        ppo_loss(logp, logp.data, [1.0, 1.0], mask, clip)
