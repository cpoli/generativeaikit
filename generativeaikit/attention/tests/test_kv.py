import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention import (
    GroupedQueryAttention,
    LatentCache,
    MultiHeadLatentAttention,
    MultiQueryAttention,
    SelfAttention,
    cache_bytes,
    mha_to_gqa,
)


def _filled(attn: nn.Module, x: nn.Tensor) -> nn.KVCache:
    cache = attn.new_cache()  # type: ignore[operator]
    attn(x, kv_cache=cache)
    return cache


def test_cache_bytes_scale_with_kv_heads_and_latent_width(x: nn.Tensor) -> None:
    B, T, D, H = 2, 6, 8, 4
    per = B * T * 8  # float64 numbers per token-row
    assert cache_bytes([_filled(SelfAttention(D, H), x)]) == 2 * D * per
    assert cache_bytes([_filled(GroupedQueryAttention(D, H, n_kv_heads=2), x)]) == 2 * 4 * per
    assert cache_bytes([_filled(MultiQueryAttention(D, H), x)]) == 2 * 2 * per
    assert cache_bytes([_filled(MultiHeadLatentAttention(D, H, d_latent=3), x)]) == 3 * per


def test_grouped_query_with_one_group_per_head_has_mha_parameter_count() -> None:
    assert GroupedQueryAttention(8, 4).num_parameters() == SelfAttention(8, 4).num_parameters()
    assert MultiQueryAttention(8, 4).num_parameters() < SelfAttention(8, 4).num_parameters()
    with pytest.raises(ValueError, match="divide"):
        GroupedQueryAttention(8, 4, n_kv_heads=3)


@pytest.mark.parametrize("bias", [True, False])
def test_mha_to_gqa_is_exact_for_full_groups_and_pools_otherwise(bias: bool, x: nn.Tensor) -> None:
    mha = SelfAttention(8, 4, rng=0, bias=bias)
    assert np.allclose(mha_to_gqa(mha, 4)(x).data, mha(x).data)
    mqa = mha_to_gqa(mha, 1)
    w = mha.qkv.weight.data[:, 8:16].reshape(8, 4, 2).mean(1)
    assert np.allclose(mqa.kv.weight.data[:, :2], w)
    assert (mqa.q.bias is None) is not bias


def test_mha_to_gqa_needs_a_packed_layer() -> None:
    with pytest.raises(TypeError, match="packed"):
        mha_to_gqa(MultiQueryAttention(8, 4), 2)
    with pytest.raises(TypeError, match="packed"):
        mha_to_gqa(nn.Linear(2, 2), 1)


def test_latent_attention_needs_its_own_cache(x: nn.Tensor) -> None:
    with pytest.raises(TypeError, match="update_latent"):
        LatentCache().update(x, x)
    with pytest.raises(TypeError, match="LatentCache"):
        MultiHeadLatentAttention(8, 2)(x, kv_cache=nn.KVCache())
    assert isinstance(MultiHeadLatentAttention(8, 2).new_cache(), LatentCache)
