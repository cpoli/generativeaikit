"""Attention, the Transformer block and TinyGPT: masks, the KV cache, generation."""

import numpy as np
import pytest

import generativeaikit as lk
from generativeaikit.neural.systems import functional as F
from generativeaikit.neural.systems.attention import _packed_attention

nn = lk.neural


def leaf(shape, seed):
    return nn.Tensor(np.random.default_rng(seed).standard_normal(shape), requires_grad=True)


def check(fn, *inputs):
    result = nn.gradcheck(fn, list(inputs))
    assert result.passed, (result.max_abs_error, result.max_rel_error)


def test_sinusoidal_positions():
    pe = nn.sinusoidal_positions(6, 4)
    assert pe.shape == (6, 4)
    assert np.allclose(pe[3], [np.sin(3), np.cos(3), np.sin(3 / 100), np.cos(3 / 100)])
    with pytest.raises(ValueError):
        nn.sinusoidal_positions(0, 4)


def test_packed_attention_matches_sdpa():
    qkv = leaf((2, 5, 3, 2, 3), 0)  # (B, T, 3, H, d)
    mask = np.triu(np.ones((5, 5), dtype=bool), 1)
    q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, mask).transpose(0, 2, 1, 3)
    assert np.allclose(_packed_attention(qkv, mask).data, ref.data)
    check(lambda t: _packed_attention(t, mask), qkv)
    check(lambda t: _packed_attention(t, None), qkv)


def test_sdpa_partial_gradients():
    q, k, v = leaf((2, 4, 3), 0), leaf((2, 5, 3), 1), leaf((2, 5, 2), 2)
    qc, kc = nn.Tensor(q.data), nn.Tensor(k.data)
    check(lambda k, v: F.scaled_dot_product_attention(qc, k, v), k, v)
    check(lambda q, v: F.scaled_dot_product_attention(q, kc, v), q, v)


def test_causal_attention_is_causal_and_gradchecks():
    attn = nn.CausalSelfAttention(8, 2, rng=0)
    x = leaf((2, 5, 8), 1)
    y = attn(x).data
    x2 = nn.Tensor(x.data.copy())
    x2.data[:, 3:] += 10.0  # the future cannot change the past
    assert np.allclose(attn(x2).data[:, :3], y[:, :3])
    check(lambda x: attn(x), x)
    check(lambda w: nn.CausalSelfAttention(8, 2, rng=0)(x) * 0 + attn(x) * w, leaf((8,), 2))


def test_attention_user_mask_and_encoder():
    enc = nn.CausalSelfAttention(4, 1, rng=0, causal=False, bias=False)
    assert enc.qkv.bias is None
    x = leaf((1, 3, 4), 0)
    full = enc(x).data
    x2 = nn.Tensor(x.data.copy())
    x2.data[:, 2] += 5.0
    assert not np.allclose(enc(x2).data[:, 0], full[:, 0])  # sees the future
    mask = np.array([False, False, True])  # hide the last key from everyone
    assert np.allclose(enc(x2, mask).data[:, :2], enc(x, mask).data[:, :2])
    causal = nn.CausalSelfAttention(4, 1, rng=0)
    both = causal(x, np.array([[False, True, False]] * 3) & ~np.eye(3, dtype=bool))
    assert both.shape == (1, 3, 4)


def test_attention_kv_cache_equals_full_forward():
    attn = nn.CausalSelfAttention(8, 2, rng=0)
    x = leaf((2, 6, 8), 1)
    full = attn(x).data
    cache = nn.KVCache()
    assert cache.length == 0
    parts = [attn(x[:, :4], kv_cache=cache), attn(x[:, 4:5], kv_cache=cache)]
    parts.append(attn(x[:, 5:], kv_cache=cache))
    assert cache.length == 6 and cache.k.shape == (2, 2, 6, 4)
    assert np.allclose(np.concatenate([p.data for p in parts], axis=1), full)


def test_attention_errors():
    with pytest.raises(ValueError, match="divisible"):
        nn.CausalSelfAttention(6, 4)
    with pytest.raises(ValueError, match="expected input"):
        nn.CausalSelfAttention(4, 2)(nn.Tensor(np.zeros((3, 4))))


def test_transformer_block():
    block = nn.TransformerBlock(8, 2, rng=0)
    x = leaf((2, 3, 8), 1)
    assert block(x).shape == (2, 3, 8)
    check(lambda x: block(x), x)
    names = {n.split(".")[0] for n, _ in block.named_parameters()}
    assert names == {"ln1", "attn", "ln2", "mlp"}
    noisy = nn.TransformerBlock(8, 2, rng=0, dropout=0.5)
    assert not np.allclose(noisy(x).data, block(x).data)
    assert np.allclose(noisy.eval()(x).data, block(x).data)


def test_configs_and_parameter_counts():
    tiny = nn.TinyGPT.from_config(nn.TINY_25K)
    small = nn.TinyGPT.from_config(nn.SMALL_100K)
    assert tiny.non_embedding_parameters() == 25_472 and tiny.num_parameters() == 29_184
    assert small.non_embedding_parameters() == 100_096 and small.num_parameters() == 109_568
    assert tiny.non_embedding_parameters() <= 25_000 * 1.02


def test_gpt_init_and_tied_head():
    model = nn.TinyGPT(vocab=11, d_model=8, n_layers=2, n_heads=2, context=6, seed=0)
    stds = {n: t.data.std() for n, t in model.named_parameters() if t.ndim == 2}
    assert abs(stds["blocks.0.attn.qkv.weight"] - 0.02) < 0.005
    assert abs(stds["blocks.0.attn.proj.weight"] - 0.01) < 0.004  # 0.02 / sqrt(4)
    assert model.head is None
    ids = np.array([[1, 2, 3]])
    logits = model(ids)
    assert logits.shape == (1, 3, 11)
    loss = model.loss(ids, np.array([[2, 3, 4]]))
    assert abs(loss.item() - np.log(11)) < 0.05
    loss.backward()
    assert model.tok.weight.grad is not None and model.pos.weight.grad is not None
    same = nn.TinyGPT(vocab=11, d_model=8, n_layers=2, n_heads=2, context=6, seed=0)
    assert np.array_equal(same(ids).data, logits.data)


def test_gpt_sinusoidal_untied_gradcheck():
    model = nn.TinyGPT(4, 4, 1, 2, 5, seed=1, positions="sinusoidal", tie_weights=False)
    assert model.pos is None and model.head is not None
    names = [n for n, _ in model.named_parameters()]
    assert "head.weight" in names and not any(n.startswith("pos.") for n in names)
    ids = np.array([[0, 3, 1]])

    def fn(w):
        model.head.weight = w
        return model(ids)

    check(fn, nn.Tensor(model.head.weight.data * 10, requires_grad=True))


def test_gpt_cache_matches_full_forward():
    model = nn.TinyGPT(9, 8, 2, 2, 8, seed=0)
    ids = np.random.default_rng(0).integers(0, 9, (2, 7))
    cache = model.new_cache()
    steps = [model(ids[:, :3], cache)] + [model(ids[:, t : t + 1], cache) for t in range(3, 7)]
    assert np.allclose(np.concatenate([s.data for s in steps], axis=1), model(ids).data)


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_generate_cache_equals_recompute(temperature):
    model = nn.TinyGPT(9, 8, 2, 2, 6, seed=0)
    prompt = np.array([1, 2, 3])
    kw = {"steps": 10, "temperature": temperature}  # 13 tokens: the window slides
    a = model.generate(prompt, rng=np.random.default_rng(4), **kw)
    b = model.generate(prompt, rng=np.random.default_rng(4), use_cache=False, **kw)
    assert np.array_equal(a, b) and len(a) == 13 and np.array_equal(a[:3], prompt)
    assert np.array_equal(model.generate(prompt, steps=3), model.generate(prompt, steps=3))
    assert np.array_equal(model.generate([5], steps=0), [5])


def test_gpt_errors():
    with pytest.raises(ValueError, match="positions"):
        nn.TinyGPT(4, 4, 1, 2, 5, positions="rotary")
    model = nn.TinyGPT(4, 4, 1, 2, 5)
    with pytest.raises(ValueError, match="exceed the context"):
        model(np.zeros((1, 6), dtype=int))
    cache = model.new_cache()
    model(np.zeros((1, 4), dtype=int), cache)
    with pytest.raises(ValueError, match="exceed the context"):
        model(np.zeros((1, 2), dtype=int), cache)
    with pytest.raises(ValueError, match="layers"):
        model(np.zeros((1, 1), dtype=int), cache * 2)
    with pytest.raises(ValueError, match="non-empty"):
        model.generate([], steps=1)


def test_sample_logits():
    logits = np.array([0.0, 2.0, 1.0])
    rng = np.random.default_rng(0)
    assert nn.sample_logits(logits, 0, rng) == 1
    draws = np.array([nn.sample_logits(logits, 1.0, rng) for _ in range(4000)])
    p = np.exp(logits) / np.exp(logits).sum()
    assert np.allclose(np.bincount(draws, minlength=3) / 4000, p, atol=0.03)
    cold = [nn.sample_logits(logits, 0.05, rng) for _ in range(50)]
    assert set(cold) == {1}
    with pytest.raises(TypeError):
        nn.sample_logits(logits, True, rng)
    with pytest.raises(ValueError):
        nn.sample_logits(logits, -1.0, rng)
    with pytest.raises(ValueError):
        nn.sample_logits(logits, float("inf"), rng)


def test_block_causal_flag():
    x = nn.Tensor(np.random.default_rng(0).standard_normal((1, 4, 8)))
    causal = nn.TransformerBlock(8, 2, rng=0)
    encoder = nn.TransformerBlock(8, 2, rng=0, causal=False)
    changed = nn.Tensor(x.data.copy())
    changed.data[0, -1, 0] += 1.0
    assert np.allclose(causal(x).data[0, 0], causal(changed).data[0, 0])
    assert not np.allclose(encoder(x).data[0, 0], encoder(changed).data[0, 0])


def test_generate_batch():
    model = nn.TinyGPT(vocab=7, d_model=8, n_layers=1, n_heads=2, context=5, seed=0)
    prompts = np.array([[1, 2], [3, 4], [5, 6]])
    greedy = model.generate(prompts, steps=6, temperature=0.0)
    assert greedy.shape == (3, 8)
    for row, prompt in zip(greedy, prompts, strict=True):
        assert np.array_equal(row, model.generate(prompt, steps=6, temperature=0.0))
    one = model.generate(prompts[:1], steps=6, rng=np.random.default_rng(1))
    assert np.array_equal(one[0], model.generate(prompts[0], 6, rng=np.random.default_rng(1)))
    with pytest.raises(ValueError, match="1-D"):
        model.generate(prompts[None], steps=1)
