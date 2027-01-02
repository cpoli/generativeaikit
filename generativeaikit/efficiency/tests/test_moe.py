"""Tests for Jacobs' mixture of experts, noisy top-k routing and Switch load balancing."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def test_single_expert_loss_is_half_squared_error() -> None:
    moe = ef.MixtureOfExperts(2, 1, n_experts=1, rng=0)
    x = np.random.default_rng(0).normal(size=(6, 2))
    d = np.random.default_rng(1).normal(size=(6, 1))
    o = moe.experts[0](nn.Tensor(x)).data
    assert abs(moe.loss(nn.Tensor(x), d).item() - np.mean(0.5 * np.sum((d - o) ** 2, 1))) < 1e-10
    assert np.allclose(moe(nn.Tensor(x)).data, o)


def test_mixture_loss_gradcheck() -> None:
    moe = ef.MixtureOfExperts(2, 2, n_experts=3, rng=0)
    x = nn.Tensor(np.random.default_rng(0).normal(size=(5, 2)))
    d = np.random.default_rng(1).normal(size=(5, 2))

    def f(Wg: nn.Tensor, W0: nn.Tensor) -> nn.Tensor:
        moe.gate.weight, moe.experts[0].weight = Wg, W0
        return moe.loss(x, d)

    w = [nn.Tensor(moe.gate.weight.data, True), nn.Tensor(moe.experts[0].weight.data, True)]
    assert nn.gradcheck(f, w).passed


def test_load_balancing_loss_bounds() -> None:
    uniform = nn.Tensor(np.full((6, 3), 1 / 3))
    assert abs(ef.load_balancing_loss(uniform, np.array([0, 0, 0, 0, 0, 1])).item() - 1) < 1e-12
    onehot = nn.Tensor(np.eye(3)[[0, 0, 0, 0, 1, 2]])
    expert = np.array([0, 0, 0, 0, 1, 2])
    f = np.bincount(expert) / 6
    loss = ef.load_balancing_loss(onehot, expert).item()
    assert abs(loss - 3 * np.sum(f**2)) < 1e-12 and loss > 1  # Cauchy-Schwarz
    balanced = nn.Tensor(np.eye(3)[[0, 1, 2]])
    assert abs(ef.load_balancing_loss(balanced, np.array([0, 1, 2])).item() - 1) < 1e-12
    p = nn.Tensor(np.full((2, 2), 0.5), True)
    ef.load_balancing_loss(p, np.array([[0, 1], [0, 0]])).backward()
    assert np.allclose(p.grad, [[0.75, 0.25], [0.75, 0.25]])  # E f_i / N


def test_importance_loss_is_cv_squared() -> None:
    g = np.array([[0.9, 0.1], [0.7, 0.3]])
    imp = g.sum(0)
    assert abs(ef.importance_loss(nn.Tensor(g)).item() - imp.var() / imp.mean() ** 2) < 1e-12
    assert nn.gradcheck(ef.importance_loss, [nn.Tensor(g, True)]).passed


def test_switch_layer_single_expert_and_gates() -> None:
    x = nn.Tensor(np.random.default_rng(0).normal(size=(2, 3, 4)))
    one = ef.MoELayer(4, n_experts=1, rng=0)
    assert np.allclose(one(x).data, one.experts[0](x).data)  # gate p = 1
    top2 = ef.MoELayer(4, n_experts=4, k=2, rng=0)
    top2(x)
    g = top2.gate_values.data
    assert np.allclose(g.sum(axis=1), 1.0) and np.all((g > 0).sum(axis=1) == 2)
    top1 = ef.MoELayer(4, n_experts=4, k=1, rng=0)
    top1(x)
    assert np.all(top1.gate_values.data.sum(axis=1) < 1)  # Switch keeps p_i
    assert top1.stats.utilization.sum() == pytest.approx(1.0)


def test_capacity_drops_overflow_in_token_order() -> None:
    layer = ef.MoELayer(2, n_experts=2, k=1, capacity_factor=0.5, rng=0)
    layer.router.weight.data = np.array([[1.0, 0.0], [0.0, 0.0]])  # all tokens to expert 0
    x = nn.Tensor(np.abs(np.random.default_rng(0).normal(size=(8, 2))) + 0.1)
    y = layer(x)
    assert layer.capacity(8) == 2
    assert layer.stats.load.tolist() == [2, 0] and layer.stats.dropped == 6
    assert np.allclose(y.data[2:], 0.0) and not np.allclose(y.data[:2], 0.0)
    assert ef.MoELayer(2, 2).capacity(8) is None


def test_moe_layer_gradcheck_and_noise() -> None:
    layer = ef.MoELayer(3, n_experts=3, k=2, hidden=4, noise=True, rng=0)
    x = nn.Tensor(np.random.default_rng(1).normal(size=(5, 3)))
    layer.eval()

    def f(Wr: nn.Tensor, W1: nn.Tensor) -> nn.Tensor:
        layer.router.weight, layer.experts[1].layers[0].weight = Wr, W1
        return layer(x) + layer.aux_loss

    w = [
        nn.Tensor(layer.router.weight.data, True),
        nn.Tensor(layer.experts[1].layers[0].weight.data, True),
    ]
    assert nn.gradcheck(f, w).passed
    clean = layer(x).data
    layer.train()
    noisy = layer(x)
    noisy.sum().backward()
    assert not np.allclose(noisy.data, clean)
    assert layer.noise_router.weight.grad is not None


def test_forward_pass_leaves_the_parameters_unchanged() -> None:
    layer = ef.MoELayer(3, n_experts=3, k=2, hidden=4, noise=True, shared=1, rng=0)
    model = nn.Module()
    model.block = layer  # nested, as in a transformer
    names, count = [n for n, _ in model.named_parameters()], model.num_parameters()
    state = model.state_dict()
    (layer(nn.Tensor(np.ones((5, 3)))).sum() + layer.aux_loss).backward()
    assert layer.gate_values.shape == (5, 3)
    assert [n for n, _ in model.named_parameters()] == names
    assert model.num_parameters() == count
    model.load_state_dict(state)  # a state saved before the pass still loads


def test_moe_validation() -> None:
    with pytest.raises(ValueError):
        ef.MoELayer(2, n_experts=2, k=3)
    with pytest.raises(ValueError):
        ef.MoELayer(2, n_experts=2, capacity_factor=0.0)


def test_shared_experts_add_to_every_token() -> None:
    x = nn.Tensor(np.random.default_rng(0).normal(size=(10, 4)))
    plain = ef.MoELayer(4, 3, k=1, rng=0)
    layer = ef.MoELayer(4, 3, k=1, rng=0, shared=2)
    want = plain(x).data + sum(expert(x).data for expert in layer.shared)
    assert np.allclose(layer(x).data, want, rtol=1e-6)


def test_shared_experts_must_not_be_negative() -> None:
    with pytest.raises(ValueError, match="shared"):
        ef.MoELayer(4, 3, shared=-1)
