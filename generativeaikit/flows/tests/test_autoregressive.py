"""MADE, MAF and IAF: masks, normalization and the autoregressive property."""

from __future__ import annotations

import numpy as np

from generativeaikit import flows
from generativeaikit import neural as nn


def test_made_masks_degrees() -> None:
    masks = flows.made_masks(3, [4], outputs_per_dim=2)
    assert [m.shape for m in masks] == [(3, 4), (4, 6)]
    connect = masks[0] @ masks[1]  # paths from input j to output k
    out_coord = np.arange(6) % 3
    for j in range(3):
        for k in range(6):
            assert (connect[j, k] > 0) == (j < out_coord[k])


def test_made_masks_one_dimension_has_no_connections() -> None:
    masks = flows.made_masks(1, [3])
    assert (masks[0] @ masks[1]).sum() == 0


def test_made_outputs_depend_only_on_earlier_inputs() -> None:
    made = flows.MADE(4, [16, 16], outputs_per_dim=2, rng=0)
    x = np.random.default_rng(0).normal(size=(1, 4))
    base = made(nn.Tensor(x)).data
    for j in range(4):
        bumped = x.copy()
        bumped[0, j] += 1.0
        diff = np.abs(made(nn.Tensor(bumped)).data - base).max(axis=1)[0]
        assert np.all(diff[: j + 1] == 0) and np.all(diff[j + 1 :] > 0)


def test_made_is_a_normalized_distribution_over_bit_vectors() -> None:
    made = flows.MADE(5, [12], rng=1)
    for p in made.parameters():
        p.data[...] *= 3.0
    codes = (np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1
    assert abs(np.exp(made.log_prob_binary(codes).data).sum() - 1.0) < 1e-12


def test_maf_jacobian_is_triangular() -> None:
    f = flows.MAF(3, hidden=[8], rng=0)
    for p in f.parameters():
        p.data[...] += 0.3
    x = np.random.default_rng(1).normal(size=(2, 3))
    J = flows.brute_force_jacobian(lambda a: f.forward(a).data, x)
    assert np.allclose(np.triu(J, 1), 0.0, atol=1e-9)


def test_maf_and_iaf_scales_are_bounded() -> None:
    for cls in (flows.MAF, flows.IAF):
        f = cls(2, hidden=[4], scale_bound=0.25, rng=0)
        for p in f.parameters():
            p.data[...] *= 50.0
        ld = f.log_det(np.random.default_rng(0).normal(size=(20, 2))).data
        assert np.all(np.abs(ld) <= 2 * 0.25 + 1e-12)
