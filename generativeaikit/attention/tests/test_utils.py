import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention.utils import (
    as_generator,
    attend,
    attention_mask,
    merge_heads,
    mlp_width_for,
    probabilities,
    split_heads,
)


def test_as_generator_passes_generators_through_and_rejects_other_types() -> None:
    g = np.random.default_rng(1)
    assert as_generator(g) is g
    with pytest.raises(TypeError):
        as_generator("seed")  # type: ignore[arg-type]


def test_split_then_merge_heads_is_the_identity() -> None:
    a = nn.Tensor(np.arange(48.0).reshape(2, 3, 8))
    s = split_heads(a, 4)
    assert s.shape == (2, 4, 3, 2)
    assert np.array_equal(s.data[0, 1, 2], a.data[0, 2, 2:4])
    assert np.array_equal(merge_heads(s).data, a.data)


def test_attention_mask_ors_a_user_mask_into_the_causal_mask() -> None:
    user = np.array([[False, True, False]] * 2)
    m = attention_mask(2, 1, True, user)
    assert m is not None
    assert m.tolist() == [[False, True, True], [False, True, False]]
    m = attention_mask(2, 1, False, user)
    assert m is not None
    assert np.array_equal(m, user)


def test_attend_with_bias_and_mask_matches_the_numpy_formula() -> None:
    rng = np.random.default_rng(0)
    q, k, v = (rng.normal(size=(2, 3, 4)) for _ in range(3))
    bias = rng.normal(size=(3, 3))
    mask = np.triu(np.ones((3, 3), dtype=bool), 1)
    out = attend(nn.Tensor(q), nn.Tensor(k), nn.Tensor(v), mask, bias).data
    assert np.allclose(out, probabilities(q, k, mask, bias) @ v)
    assert np.allclose(
        attend(nn.Tensor(q), nn.Tensor(k), nn.Tensor(v), mask).data, probabilities(q, k, mask) @ v
    )


def test_attend_with_a_bias_has_correct_gradients() -> None:
    rng = np.random.default_rng(1)
    q, k, v = (nn.Tensor(rng.normal(size=(1, 3, 2)), requires_grad=True) for _ in range(3))
    bias = rng.normal(size=(3, 3))
    mask = np.triu(np.ones((3, 3), dtype=bool), 1)
    assert nn.gradcheck(lambda a, b, c: attend(a, b, c, mask, bias), [q, k, v]).passed


def test_mlp_width_for_inverts_an_affine_parameter_count() -> None:
    assert mlp_width_for(lambda h: nn.Linear(4, h), 50) == 10  # 5 h parameters
    assert mlp_width_for(lambda h: nn.Linear(4, h), 1) == 1


def test_attend_with_a_bias_and_no_mask_is_a_shifted_softmax() -> None:
    from generativeaikit.attention.utils.heads import attend

    g = np.random.default_rng(3)
    q, k, v = (g.normal(size=(2, 3, 4)) for _ in range(3))
    b = g.normal(size=(3, 3))
    z = q @ k.transpose(0, 2, 1) / 2 + b
    p = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    out = attend(nn.Tensor(q), nn.Tensor(k), nn.Tensor(v), bias=b)
    assert np.allclose(out.data, p @ v)
