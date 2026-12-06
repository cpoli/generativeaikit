"""Hooks read, cache and overwrite activations, and restore the model afterwards."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    HeadAttention,
    HookedTransformer,
    head_weights,
    hook_names,
    hooks,
    named_modules,
    patch_hook,
    run_with_cache,
)


class Plain(nn.Module):
    def forward(self, x):
        return x.data  # not a Tensor


class Holder(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Plain()

    def forward(self, x):
        return self.inner(x)


def test_named_modules_and_hook_names(full):
    mods = named_modules(full)
    assert mods[""] is full and "blocks.1.mlp" in mods
    names = hook_names(full)
    assert "blocks.0.attn.hook_pattern" in names and "hook_resid_final" in names
    attn = hook_names(HookedTransformer(5, 8, 1, 2, 4, mlp=False, norm=False))
    assert not any("mlp" in n for n in attn)


def test_hooks_replace_and_restore(full):
    ids = np.array([[1, 2, 3]])
    base = full(ids).data
    with hooks(full, {"hook_resid_final": lambda out, name: out * 0.0}):
        assert np.allclose(full(ids).data, 0.0)
    with hooks(full, {"hook_resid_final": lambda out, name: None}):
        assert np.allclose(full(ids).data, base)
    assert np.allclose(full(ids).data, base)
    assert "forward" not in vars(full.hook_resid_final)


def test_hooks_restore_an_instance_forward(full):
    ids = np.array([[1, 2]])
    with hooks(full, {"hook_embed": lambda out, name: out * 2.0}):
        inner = full.hook_embed.forward
        with hooks(full, {"hook_embed": lambda out, name: out}):
            pass
        assert full.hook_embed.forward is inner
        full(ids)


def test_hooks_errors(full):
    with pytest.raises(KeyError):
        hooks(full, {"nope": lambda o, n: o}).__enter__()
    holder = Holder()
    with pytest.raises(TypeError), hooks(holder, {"inner": lambda o, n: o}):
        holder(nn.Tensor(np.ones(2)))


def test_run_with_cache(full):
    ids = np.array([[1, 2, 3]])
    out, cache = run_with_cache(full, ids)
    assert set(cache.names) == set(hook_names(full)) and "hook_embed" in cache
    assert cache["blocks.0.attn.hook_pattern"].shape == (1, 2, 3, 3)
    zero = {"blocks.0.hook_attn_out": lambda o, n: o * 0.0}
    _, cache = run_with_cache(full, ids, names=["blocks.0.hook_attn_out"], fns=zero)
    assert np.allclose(cache["blocks.0.hook_attn_out"], 0.0)
    _, cache = run_with_cache(full, ids, names=["hook_embed"], fns=zero)
    resid = cache["hook_embed"]
    assert np.allclose(resid, full.tok.weight.data[ids])


def test_patch_hook():
    hook = patch_hook(np.zeros((2, 3)), (slice(None), 1))
    assert hook(nn.Tensor(np.ones((2, 3))), "x").data.tolist() == [[1, 0, 1], [1, 0, 1]]
    with pytest.raises(ValueError):
        hook(nn.Tensor(np.ones(3)), "x")


def test_head_attention_matches_engine():
    rng = np.random.default_rng(0)
    att = HeadAttention(8, 2, rng=3)
    x = nn.Tensor(rng.normal(size=(2, 5, 8)))
    assert np.allclose(att(x).data, att.attn(x).data)
    Wq, Wk, Wv, Wo = head_weights(att)
    _, cache = run_with_cache(att, x)
    q = x.data[0] @ Wq[1]
    k = x.data[0] @ Wk[1]
    s = q @ k.T / np.sqrt(4) + np.triu(np.full((5, 5), -np.inf), 1)
    p = np.exp(s - s.max(1, keepdims=True))
    assert np.allclose(cache["hook_pattern"][0, 1], p / p.sum(1, keepdims=True))
    z = cache["hook_z"][0]
    assert np.allclose(sum(z[:, h] @ Wo[h] for h in range(2)), att(x).data[0])
    assert np.allclose(z[:, 1], cache["hook_pattern"][0, 1] @ (x.data[0] @ Wv[1]))


def test_transformer_shapes_and_errors(full):
    m = HookedTransformer(7, 8, 1, 2, 4, n_out=3)
    assert m(np.zeros((2, 4), dtype=int)).shape == (2, 4, 3)
    with pytest.raises(ValueError):
        full(np.zeros((1, 9), dtype=int))
    x = full.residual(np.array([[1, 2]]))
    assert np.allclose(full.unembed_residual(x).data, full(np.array([[1, 2]])).data)
    m = HookedTransformer(7, 8, 1, 2, 4, mlp=True, norm=False)
    assert m.blocks[0].ln2 is None and m(np.zeros((1, 2), dtype=int)).shape == (1, 2, 7)


def test_gradients_flow_through_hooks(full):
    ids = np.array([[1, 2, 3]])
    with hooks(full, {"hook_resid_final": lambda out, name: out * 2.0}):
        full(ids).sum().backward()
    assert full.tok.weight.grad is not None
