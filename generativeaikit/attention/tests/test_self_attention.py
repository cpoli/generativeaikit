import functools

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention import (
    ALiBiAttention,
    GroupedQueryAttention,
    MaskedAttention,
    MultiHeadLatentAttention,
    MultiQueryAttention,
    RelativeAttention,
    RotaryAttention,
    SelfAttention,
    attention_probs,
    sliding_window_mask,
)

VARIANTS = {
    "mha": SelfAttention,
    "relative": functools.partial(RelativeAttention, max_distance=2),
    "rope": RotaryAttention,
    "pi": functools.partial(RotaryAttention, scale=2.0),
    "alibi": ALiBiAttention,
    "window": functools.partial(
        MaskedAttention, pattern=functools.partial(sliding_window_mask, window=3)
    ),
    "gqa": functools.partial(GroupedQueryAttention, n_kv_heads=2),
    "mqa": MultiQueryAttention,
    "mla": functools.partial(MultiHeadLatentAttention, d_latent=4),
}


def test_self_attention_equals_the_engine_layer_with_the_same_weights(x: nn.Tensor) -> None:
    ref = nn.CausalSelfAttention(8, 4, rng=3)
    attn = SelfAttention(8, 4, rng=0)
    attn.load_state_dict(ref.state_dict())
    assert np.allclose(attn(x).data, ref(x).data)
    assert np.allclose(attn.probs(x), attention_probs(ref, x))


@pytest.mark.parametrize("name", VARIANTS)
def test_cached_decoding_equals_a_full_recompute(name: str, x: nn.Tensor) -> None:
    attn = VARIANTS[name](8, 4, rng=1)
    full = attn(x).data
    cache = attn.new_cache()
    parts = [attn(x[:, :3], kv_cache=cache)] + [
        attn(x[:, t : t + 1], kv_cache=cache) for t in (3, 4, 5)
    ]
    assert cache.length == 6
    assert np.allclose(np.concatenate([p.data for p in parts], axis=1), full)


@pytest.mark.parametrize("name", VARIANTS)
def test_variants_are_causal_and_have_correct_input_gradients(name: str, x: nn.Tensor) -> None:
    attn = VARIANTS[name](8, 4, rng=2)
    p = attn.probs(x)
    assert np.allclose(p.sum(-1), 1.0)
    assert np.all(p[..., np.triu_indices(6, 1)[0], np.triu_indices(6, 1)[1]] == 0)
    xs = nn.Tensor(x.data[:1, :4], requires_grad=True)
    assert nn.gradcheck(lambda a: attn(a), [xs]).passed


def test_non_causal_attention_sees_the_future_and_supports_no_bias(x: nn.Tensor) -> None:
    attn = SelfAttention(8, 2, rng=0, bias=False, causal=False)
    assert attn.qkv.bias is None
    assert attn.probs(x)[0, 0, 0, -1] > 0
    blocked = attn.probs(x, mask=np.eye(6, dtype=bool))
    assert np.all(np.diagonal(blocked, axis1=-2, axis2=-1) == 0)


def test_bad_shapes_and_layers_are_rejected(x: nn.Tensor) -> None:
    with pytest.raises(ValueError, match="divisible"):
        SelfAttention(6, 4)
    with pytest.raises(ValueError, match="expected input"):
        SelfAttention(4, 2)(x)
    with pytest.raises(TypeError, match="self-attention"):
        attention_probs(nn.Linear(8, 8), x)


def test_attention_probs_rejects_other_modules(x: nn.Tensor) -> None:
    from generativeaikit.attention import attention_probs

    with pytest.raises(TypeError, match="self-attention"):
        attention_probs(nn.Linear(8, 8), x)


def test_attention_probs_of_a_variant_is_its_own_probs(x: nn.Tensor) -> None:
    from generativeaikit.attention import attention_probs

    attn = VARIANTS["alibi"](8, 2, rng=0)
    assert np.allclose(attention_probs(attn, x), attn.probs(x))
