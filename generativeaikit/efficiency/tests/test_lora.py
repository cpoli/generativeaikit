"""Tests for LoRA adapters, QLoRA's frozen NF4 base and merging."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn


def test_lora_starts_at_base_and_counts_parameters() -> None:
    base = nn.Linear(10, 6, rng=0)
    lora = ef.LoRALinear(base, rank=3, alpha=6.0, rng=1)
    x = nn.Tensor(np.random.default_rng(0).normal(size=(4, 10)))
    assert np.allclose(lora(x).data, base(x).data)
    assert lora.scale == 2.0
    assert [p.size for p in ef.trainable_parameters(lora)] == [30, 18]  # r(in + out)
    for bad in [0, 7]:
        with pytest.raises(ValueError):
            ef.LoRALinear(base, rank=bad)
    with pytest.raises(ValueError):
        ef.LoRALinear(base, rank=2, alpha=-1.0)


def test_lora_gradient_and_rank_bound() -> None:
    base = nn.Linear(5, 4, rng=0)
    lora = ef.LoRALinear(base, rank=2, rng=1)
    lora.B.data = np.random.default_rng(2).normal(size=(2, 4))
    x = nn.Tensor(np.random.default_rng(3).normal(size=(3, 5)))

    def f(A: nn.Tensor, B: nn.Tensor) -> nn.Tensor:
        lora.A, lora.B = A, B
        return lora(x)

    assert nn.gradcheck(f, [nn.Tensor(lora.A.data, True), nn.Tensor(lora.B.data, True)]).passed
    assert np.linalg.matrix_rank(lora.delta()) <= 2
    (lora(x) ** 2).sum().backward()
    assert base.weight.grad is None and lora.A.grad is not None


def test_lora_fits_a_rank_r_shift_that_rank_r_minus_one_cannot() -> None:
    rng = np.random.default_rng(0)
    base = nn.Linear(6, 6, bias=False, rng=0)
    shift = rng.normal(size=(6, 2)) @ rng.normal(size=(2, 6))
    x = rng.normal(size=(64, 6))
    y = x @ (base.weight.data + shift)
    errors = []
    for r in [1, 2]:
        lora = ef.LoRALinear(base, rank=r, rng=1)
        opt = nn.Adam(ef.trainable_parameters(lora), lr=0.05)
        for _ in range(300):
            opt.zero_grad()
            loss = ((lora(nn.Tensor(x)) - nn.Tensor(y)) ** 2).mean()
            loss.backward()
            opt.step()
        errors.append(loss.item())
    # Eckart-Young: the best rank-1 error is the smaller singular value's share.
    s = np.linalg.svd(x @ shift, compute_uv=False)
    assert errors[0] > 0.9 * s[1] ** 2 / y.size
    assert errors[1] < 1e-4


def test_apply_lora_freezes_copy_and_merges_exactly() -> None:
    mlp = nn.MLP([4, 8, 3], rng=0)
    m = ef.apply_lora(mlp, rank=2, targets=["layers.1"])
    assert sum(p.size for p in ef.trainable_parameters(m)) == 2 * (8 + 3)
    assert all(p.requires_grad for p in mlp.parameters())  # original untouched
    m.layers[1].B.data[:] = 0.3
    x = nn.Tensor(np.random.default_rng(1).normal(size=(5, 4)))
    merged = ef.merge_lora(m)
    assert isinstance(merged.layers[1], nn.Linear)
    assert np.allclose(merged(x).data, m(x).data)
    assert len(ef.trainable_parameters(merged)) == 2
    with pytest.raises(TypeError):
        ef.apply_lora(nn.TinyGPT(8, 8, 1, 2, 4, seed=0), 1, targets=["blocks.0.attn"])
    with pytest.raises(ValueError):
        ef.apply_lora(mlp, 1, quantize="int3")


def test_qlora_base_is_the_nf4_reconstruction() -> None:
    mlp = nn.MLP([64, 4], rng=0)
    q = ef.apply_lora(mlp, rank=1, quantize="nf4")
    W = q.layers[0].base.weight.data
    assert np.allclose(W, ef.nf4_quantize(mlp.layers[0].weight.data).dequantize())
    assert len(np.unique(W[:, 0])) <= 16 * 4  # 16 levels per 64-value block
