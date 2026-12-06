import functools

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention import (
    Block,
    GatedMLP,
    MultiHeadLatentAttention,
    RotaryAttention,
    TransformerLM,
    layer_grad_norms,
    loss_by_position,
    softmax_saturation,
    task_accuracy,
    task_loss,
    task_targets,
)
from generativeaikit.attention.systems.transformer import GATES, MLPS


def test_scaling_keeps_logit_std_at_one_and_unscaled_grows_as_sqrt_d() -> None:
    dims = [4, 64]
    scaled = softmax_saturation(dims, n_samples=128)
    raw = softmax_saturation(dims, n_samples=128, scaled=False)
    assert np.allclose(scaled.logit_std, 1.0, atol=0.1)
    assert np.allclose(raw.logit_std, np.sqrt(dims), rtol=0.1)
    assert raw.jacobian_norm[1] < raw.jacobian_norm[0] and raw.entropy[1] < scaled.entropy[1]
    # closed form: entropy of a uniform softmax over 64 keys is the upper bound
    assert np.all(scaled.entropy <= np.log(64) + 1e-10)
    with pytest.raises(ValueError):
        softmax_saturation([0])


@pytest.mark.parametrize("activation", sorted(GATES))
def test_gated_mlp_is_down_of_gate_times_up(activation: str) -> None:
    mlp = GatedMLP(4, 6, rng=0, activation=activation)
    x = np.random.default_rng(0).normal(size=(3, 4))
    g = x @ mlp.gate.weight.data
    act = GATES[activation](nn.Tensor(g)).data
    assert np.allclose(
        mlp(nn.Tensor(x)).data, (act * (x @ mlp.up.weight.data)) @ mlp.down.weight.data
    )


def test_gated_mlp_rejects_unknown_activations() -> None:
    with pytest.raises(ValueError, match="activation"):
        GatedMLP(4, 6, activation="tanh")


@pytest.mark.parametrize("mlp", sorted(MLPS))
def test_block_default_widths_match_parameter_budgets(mlp: str) -> None:
    b = Block(12, 2, 0, mlp=mlp)
    expected = 2 * 12 * 48 + 48 + 12 if MLPS[mlp] is None else 3 * 12 * 32
    assert b.mlp.num_parameters() == expected


def test_block_placements_differ_and_post_norm_normalizes_the_output(x: nn.Tensor) -> None:
    pre, post = Block(8, 2, 0), Block(8, 2, 0, placement="post", norm="rms")
    y = post(x).data
    assert np.allclose((y**2).mean(-1), 1.0, atol=1e-4)
    assert not np.allclose(pre(x).data, y)
    for kw in ({"norm": "batch"}, {"mlp": "tanh"}, {"placement": "mid"}):
        with pytest.raises(ValueError):
            Block(8, 2, 0, **kw)  # type: ignore[arg-type]


@pytest.mark.parametrize("positions", ["learned", "sinusoidal", "none"])
def test_cached_generation_equals_full_recompute(positions: str) -> None:
    lm = TransformerLM(7, 8, 2, 2, context=8, seed=0, positions=positions)
    ids = np.random.default_rng(0).integers(0, 7, (2, 6))
    full = lm(ids).data
    cache = lm.new_cache()
    steps = [lm(ids[:, :4], kv_cache=cache)] + [
        lm(ids[:, t : t + 1], kv_cache=cache) for t in (4, 5)
    ]
    assert np.allclose(np.concatenate([s.data for s in steps], 1), full)


def test_swapped_attention_layers_and_their_caches() -> None:
    mla = functools.partial(MultiHeadLatentAttention, d_latent=4)
    lm = TransformerLM(7, 8, 1, 2, context=8, attention=mla, positions="sinusoidal")
    assert type(lm.new_cache()[0]).__name__ == "LatentCache"
    rope = TransformerLM(7, 8, 1, 2, context=4, attention=RotaryAttention, positions="none")
    assert rope.pos is None and rope(np.zeros((1, 12), int)).shape == (1, 12, 7)


def test_transformer_errors_and_parameter_counts() -> None:
    with pytest.raises(ValueError, match="positions"):
        TransformerLM(7, 8, 1, 2, 4, positions="rotary")
    lm = TransformerLM(7, 8, 1, 2, context=4)
    with pytest.raises(ValueError, match="context"):
        lm(np.zeros((1, 5), int))
    with pytest.raises(ValueError, match="layers"):
        lm(np.zeros((1, 2), int), kv_cache=[])
    assert lm.non_embedding_parameters() == lm.num_parameters() - 7 * 8 - 4 * 8
    post = TransformerLM(7, 8, 1, 2, context=4, placement="post")
    assert post.ln_f is None


def test_attention_maps_are_causal_distributions() -> None:
    lm = TransformerLM(7, 8, 2, 2, context=8)
    maps = lm.attention_maps(np.zeros((3, 5), int))
    assert maps.shape == (2, 3, 2, 5, 5)
    assert np.allclose(maps.sum(-1), 1) and np.all(np.triu(maps[0, 0, 0], 1) == 0)


def test_task_targets_loss_and_accuracy_score_only_masked_positions() -> None:
    lm = TransformerLM(5, 8, 1, 2, context=4)
    tokens, mask = np.array([[0, 1, 2, 3]]), np.array([[0, 0, 0, 1]], bool)
    x, y = task_targets(tokens, mask)
    assert y.tolist() == [[-1, -1, 3]]
    r = loss_by_position(lm, tokens, mask)
    assert (
        np.isnan(r.loss[:2]).all() and abs(r.loss[2] - task_loss(lm, tokens, mask).item()) < 1e-10
    )
    assert task_accuracy(lm, tokens, mask) == r.accuracy[2]


def test_loss_by_position_with_no_mask_and_an_attention_mask() -> None:
    lm = TransformerLM(5, 8, 1, 2, context=4, positions="none")
    tokens = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
    blind = np.ones((3, 3), bool)
    blind[:, 0] = False  # every query sees only token 0
    r = loss_by_position(lm, tokens, attn_mask=blind)
    assert not np.isnan(r.loss).any()
    assert not np.allclose(r.loss, loss_by_position(lm, tokens).loss)


def test_pre_norm_gradients_are_level_and_post_norm_ones_are_not() -> None:
    ids = np.random.default_rng(0).integers(0, 7, (4, 8))
    post = layer_grad_norms(TransformerLM(7, 16, 4, 2, 8, seed=0, placement="post"), ids, ids)
    assert post.shape == (4,) and post.max() / post.min() > 5 and post[-1] > post[1]
    lm = TransformerLM(7, 16, 4, 2, 8, seed=0)
    pre = layer_grad_norms(lm, ids, ids)
    assert pre.max() / pre.min() < 1.5
    assert all(p.grad is None or not np.any(p.grad) for p in lm.parameters())


def test_block_accepts_an_explicit_mlp_width() -> None:
    assert Block(8, 2, 0, mlp="swiglu", mlp_hidden=5).mlp.num_parameters() == 3 * 8 * 5
