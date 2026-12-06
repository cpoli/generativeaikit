import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention import (
    ALiBiAttention,
    RelativeAttention,
    RotaryAttention,
    alibi_slopes,
    apply_rotary,
    relative_buckets,
    rotary_angles,
)


def test_relative_buckets_clip_distances_beyond_max() -> None:
    b = relative_buckets(1, 6, 5, max_distance=2)
    assert b.tolist() == [[0, 0, 0, 0, 1, 2]]  # j - i = -5..0 clipped to -2


def test_relative_bias_matches_a_loop_over_pairs(x: nn.Tensor) -> None:
    attn = RelativeAttention(8, 2, rng=0, max_distance=2)
    q = nn.Tensor(np.random.default_rng(1).normal(size=(2, 2, 3, 4)))
    bias = attn.logit_bias(q, 1, 4).data
    a = attn.rel.weight.data
    for i in range(3):
        for j in range(4):
            r = int(np.clip(j - (1 + i), -2, 2)) + 2
            assert np.allclose(bias[:, :, i, j], q.data[:, :, i] @ a[r] / 2.0)


def test_rotation_preserves_norms_and_depends_only_on_relative_position() -> None:
    rng = np.random.default_rng(0)
    q, k = rng.normal(size=(1, 1, 1, 8)), rng.normal(size=(1, 1, 1, 8))

    def score(m: float, n: float) -> float:
        qm = apply_rotary(nn.Tensor(q), [m]).data
        kn = apply_rotary(nn.Tensor(k), [n]).data
        assert abs(np.linalg.norm(qm) - np.linalg.norm(q)) < 1e-10
        return float((qm * kn).sum())

    assert abs(score(7, 3) - score(4, 0)) < 1e-10
    assert abs(score(0, 0) - float((q * k).sum())) < 1e-10
    assert abs(score(5, 1) - score(5, 2)) > 1e-6


def test_rotary_angles_follow_the_geometric_frequencies() -> None:
    cos, sin = rotary_angles([0, 2], 4, base=100.0)
    assert np.allclose(cos[0], 1) and np.allclose(sin[0], 0)
    assert np.allclose(np.arccos(cos[1, :2]), [2.0, 0.2])
    with pytest.raises(ValueError, match="even"):
        rotary_angles([0], 3)
    with pytest.raises(ValueError, match="even"):
        RotaryAttention(6, 2)


def test_position_interpolation_squeezes_positions_by_the_scale(x: nn.Tensor) -> None:
    plain, squeezed = RotaryAttention(8, 2, rng=0), RotaryAttention(8, 2, rng=0, scale=2.0)
    q, _, _ = plain.project(x, None)
    q2, _, _ = squeezed.project(x, None)
    q_half = apply_rotary(nn.Tensor(q2.data), np.zeros(6)).data  # q2 at positions t / 2
    raw = apply_rotary(nn.Tensor(q.data), -np.arange(6)).data  # undo the plain rotation
    assert np.allclose(apply_rotary(nn.Tensor(raw), np.arange(6) / 2).data, q_half)
    with pytest.raises(ValueError):
        RotaryAttention(8, 2, scale=0.0)


def test_alibi_slopes_for_powers_of_two_and_other_head_counts() -> None:
    assert np.allclose(alibi_slopes(8), 2.0 ** -np.arange(1, 9))
    assert np.allclose(alibi_slopes(6), [2**-2, 2**-4, 2**-6, 2**-8, 2**-1, 2**-3])
    assert alibi_slopes(1).tolist() == [2.0**-8]


def test_alibi_with_constant_logits_is_a_softmax_of_the_distance_penalty() -> None:
    attn = ALiBiAttention(4, 2, rng=0, causal=False)
    attn.qkv.weight.data[...] = 0
    attn.qkv.bias.data[...] = 0  # type: ignore[union-attr]
    p = attn.probs(nn.Tensor(np.ones((1, 3, 4))))
    m = attn.slopes[0]
    row = np.exp(-m * np.array([1.0, 0.0, 1.0]))
    assert np.allclose(p[0, 0, 1], row / row.sum())
    assert np.allclose(p[0, 0], p[0, 0, ::-1, ::-1])  # symmetric when not causal
