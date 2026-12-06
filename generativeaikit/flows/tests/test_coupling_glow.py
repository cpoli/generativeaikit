"""NICE, RealNVP and Glow layers."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import flows
from generativeaikit import neural as nn


def test_coupling_needs_two_dimensions() -> None:
    with pytest.raises(ValueError, match="dim >= 2"):
        flows.AffineCoupling(1)


@pytest.mark.parametrize("parity", [0, 1])
def test_coupling_leaves_one_half_unchanged(parity: int) -> None:
    f = flows.AffineCoupling(4, hidden=[8], parity=parity, rng=0)
    x = np.random.default_rng(0).normal(size=(3, 4))
    z = f.forward(x).data
    fixed = slice(0, 2) if parity == 0 else slice(2, 4)
    assert np.array_equal(z[:, fixed], x[:, fixed])


def test_additive_coupling_is_volume_preserving() -> None:
    f = flows.AdditiveCoupling(2, hidden=[8], rng=0)
    assert np.array_equal(f.log_det(np.ones((3, 2))).data, np.zeros(3))


def test_affine_log_scale_is_bounded() -> None:
    f = flows.AffineCoupling(2, hidden=[4], scale_bound=0.5, rng=0)
    for p in f.parameters():
        p.data[...] *= 100.0
    ld = f.log_det(np.random.default_rng(0).normal(size=(50, 2))).data
    assert np.all(np.abs(ld) <= 0.5 + 1e-12)


def test_coupling_stack_kinds() -> None:
    nice = flows.coupling_stack(3, 3, kind="additive", hidden=[4])
    assert [type(f).__name__ for f in nice][-1] == "Scaling" and len(nice) == 4
    kept = [f.keep.tolist() for f in nice[:3]]  # type: ignore[attr-defined]
    assert kept[0] != kept[1] and kept[0] == kept[2]
    real = flows.coupling_stack(2, 2, hidden=[4])
    assert all(isinstance(f, flows.AffineCoupling) for f in real)
    with pytest.raises(ValueError, match="affine"):
        flows.coupling_stack(2, 2, kind="spline")


def test_permute_validates_and_has_zero_log_det() -> None:
    with pytest.raises(ValueError, match="permutation"):
        flows.Permute([0, 0])
    f = flows.Permute([1, 0])
    assert f.forward([[1.0, 2.0]]).data.tolist() == [[2.0, 1.0]]
    assert f.log_det([[1.0, 2.0]]).data.tolist() == [0.0]


def test_scaling_log_det_is_the_sum_of_log_scales() -> None:
    f = flows.Scaling(2)
    f.log_scale.data[...] = [0.3, 0.4]
    assert np.allclose(f.log_det(np.zeros((2, 2))).data, 0.7)


def test_lu_decompose_reconstructs_with_pivoting() -> None:
    A = np.random.default_rng(0).normal(size=(4, 4))
    A[0, 0] = 0.0  # forces a row swap
    P, L, U = flows.lu_decompose(A)
    assert np.allclose(P @ L @ U, A)
    assert np.allclose(L, np.tril(L)) and np.allclose(np.diag(L), 1.0)
    assert np.allclose(U, np.triu(U))
    assert np.allclose(P @ P.T, np.eye(4))


def test_invertible_linear_starts_orthogonal_and_log_det_is_slogdet() -> None:
    f = flows.InvertibleLinear(3, rng=0)
    W = f.weight().data
    assert np.allclose(W @ W.T, np.eye(3))
    f.log_s.data[...] += [0.1, 0.2, -0.5]
    f.U.data[...] += 0.3
    expected = np.linalg.slogdet(f.weight().data)[1]
    assert abs(f.log_det(np.zeros((1, 3))).item() - expected) < 1e-12
    # the masks keep L strictly lower and U strictly upper whatever the raw parameters
    f.L.data[...] = 5.0
    L = f.L.data * f.lower_mask + np.eye(3)
    assert np.allclose(np.linalg.det(L), 1.0)


def test_actnorm_inverse_log_det() -> None:
    f = flows.ActNorm(2)
    f.log_scale.data[...] = [0.5, 1.0]
    _, ld = f.inverse_and_log_det(nn.Tensor(np.zeros((2, 2))))
    assert np.allclose(ld.data, -1.5)


def test_glow_stack_mixings() -> None:
    assert isinstance(flows.glow_stack(2, 1, mixing="permute")[1], flows.Permute)
    assert len(flows.glow_stack(2, 3, hidden=[4])) == 9
    with pytest.raises(ValueError, match="mixing"):
        flows.glow_stack(2, 1, mixing="shuffle")


def test_fit_flow_reduces_nll_on_moons() -> None:
    from generativeaikit import datasets

    f = flows.FlowSequence(flows.coupling_stack(2, 4, hidden=[16], seed=0))
    r = flows.fit_flow(f, datasets.moons(256, seed=0).x, steps=60, batch=64)
    assert r.losses.shape == (60,) and r.seconds > 0
    assert r.losses[-10:].mean() < r.losses[:10].mean() - 0.2
