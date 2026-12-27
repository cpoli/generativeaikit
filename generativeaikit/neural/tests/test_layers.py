"""Module, initializers, functional ops and layers: shapes, closed forms and gradchecks."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import generativeaikit as lk

nn = lk.neural

PROPS = settings(max_examples=10, deadline=None)
SEEDS = st.integers(0, 2**32 - 1)


def leaf(shape, seed):
    return nn.Tensor(np.random.default_rng(seed).standard_normal(shape), requires_grad=True)


def check(fn, *inputs):
    result = nn.gradcheck(fn, list(inputs))
    assert result.passed, (result.max_abs_error, result.max_rel_error)


def _set(module, name, value):
    *path, last = name.split(".")
    for part in path:
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    setattr(module, last, value)


def check_module(module, *inputs, out=lambda y: y):
    """Gradcheck a module's parameters and its tensor inputs together."""
    names = [n for n, _ in module.named_parameters()]
    params = [nn.Tensor(t.data.copy(), requires_grad=True) for _, t in module.named_parameters()]

    def fn(*ts):
        for name, t in zip(names, ts, strict=False):
            _set(module, name, t)
        return out(module(*ts[len(names) :]))

    check(fn, *params, *inputs)


# Module -----------------------------------------------------------------------------


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 3, rng=0)
        self.items = [nn.Linear(3, 1, rng=1), "not a module"]
        self.tied = self.a.weight
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        return self.items[0](self.a(x))


def test_module_names_state_and_modes():
    m = Pair()
    names = [n for n, _ in m.named_parameters()]
    assert names == ["a.weight", "a.bias", "items.0.weight", "items.0.bias"]
    assert [n for n, _ in m.children()] == ["a", "items.0", "drop"]
    assert m.num_parameters() == 6 + 3 + 3 + 1
    state = m.state_dict()
    state["a.bias"][:] = 5.0  # a copy
    assert not m.a.bias.data.any()
    weight = m.a.weight
    m.load_state_dict(state)
    assert m.a.weight is weight and (m.a.bias.data == 5).all()
    assert m.eval() is m and not m.drop.training and not m.items[0].training
    m.train()
    assert m.drop.training
    m(nn.Tensor(np.ones((1, 2)))).sum().backward()
    assert m.a.weight.grad is not None
    m.zero_grad()
    assert all(p.grad is None for p in m.parameters())


def test_module_errors():
    m = Pair()
    state = m.state_dict()
    with pytest.raises(KeyError, match="missing"):
        m.load_state_dict({k: v for k, v in state.items() if k != "a.bias"})
    with pytest.raises(KeyError, match="unexpected"):
        m.load_state_dict({**state, "z": np.zeros(1)})
    with pytest.raises(ValueError, match="shape"):
        m.load_state_dict({**state, "a.bias": np.zeros(4)})
    with pytest.raises(NotImplementedError, match="Module"):
        nn.Module()()


# Initializers -----------------------------------------------------------------------


def test_fans_and_initializer_statistics():
    assert nn.fans((5,)) == (5, 5)
    assert nn.fans((3, 4)) == (3, 4)
    assert nn.fans((8, 3, 5, 5)) == (75, 200)
    rng = np.random.default_rng(0)
    shape = (400, 600)
    assert abs(nn.init_normal(shape, rng, 0.1).std() - 0.1) < 2e-3
    assert abs(nn.xavier_normal(shape, rng).std() - np.sqrt(2 / 1000)) < 1e-3
    a = np.sqrt(6 / 1000)
    w = nn.xavier_uniform(shape, rng, gain=2.0)
    assert np.abs(w).max() <= 2 * a and abs(w.std() - 2 * a / np.sqrt(3)) < 1e-3
    assert abs(nn.he_normal(shape, rng).std() - np.sqrt(2 / 400)) < 1e-3
    w = nn.he_uniform(shape, rng)
    assert np.abs(w).max() <= np.sqrt(6 / 400)
    assert abs(w.var() - 2 / 400) < 1e-4


@pytest.mark.parametrize(
    ("shape", "rng", "error"),
    [((), np.random.default_rng(0), ValueError), ((0, 2), np.random.default_rng(0), ValueError)]
    + [((2, 2), 0, TypeError)],
)
def test_initializer_errors(shape, rng, error):
    with pytest.raises(error):
        nn.he_normal(shape, rng)


def test_initializers_are_seeded():
    for init in (nn.init_normal, nn.xavier_uniform, nn.xavier_normal, nn.he_normal):
        a = init((3, 2), np.random.default_rng(7))
        assert np.array_equal(a, init((3, 2), np.random.default_rng(7)))


# Functional -------------------------------------------------------------------------


@PROPS
@given(SEEDS, st.booleans())
def test_linear_gradcheck(seed, bias):
    x, w, b = leaf((2, 3, 4), seed), leaf((4, 5), seed + 1), leaf((5,), seed + 2)
    if bias:
        check(nn.linear, x, w, b)
        assert np.allclose(nn.linear(x, w, b).data, x.data @ w.data + b.data)
    else:
        check(nn.linear, x, w)


def test_linear_partial_grads_and_errors():
    x, w = nn.Tensor(np.ones((2, 3))), leaf((3, 2), 0)
    nn.linear(x, w).sum().backward()
    assert x.grad is None and np.allclose(w.grad, 2.0)
    with pytest.raises(ValueError, match="cannot map"):
        nn.linear(x, leaf((2, 2), 0))
    with pytest.raises(ValueError, match="bias"):
        nn.linear(x, w, leaf((3,), 0))


@pytest.mark.parametrize("which", ["both", "gain", "bias", "none"])
@PROPS
@given(SEEDS)
def test_layer_norm_gradcheck(which, seed):
    x = leaf((3, 2, 5), seed)
    g = leaf((5,), seed + 1) if which in ("both", "gain") else None
    b = leaf((5,), seed + 2) if which in ("both", "bias") else None
    extra = [t for t in (g, b) if t is not None]
    check(lambda x, *t: _ln(which, x, *t), x, *extra)
    y, v = nn.layer_norm(x).data, x.data.var(-1)
    assert np.allclose(y.mean(-1), 0) and np.allclose(y.var(-1), v / (v + 1e-5))


def _ln(which, x, *t):
    if which == "both":
        return nn.layer_norm(x, *t)
    if which == "gain":
        return nn.layer_norm(x, gain=t[0])
    if which == "bias":
        return nn.layer_norm(x, bias=t[0])
    return nn.layer_norm(x)


def test_layer_norm_threaded_matches_closed_form():
    x = leaf((300, 256), 0)  # above the threading threshold
    g, b = leaf((256,), 1), leaf((256,), 2)
    y = nn.layer_norm(x, g, b)
    mu, var = x.data.mean(-1, keepdims=True), x.data.var(-1, keepdims=True)
    assert np.allclose(y.data, (x.data - mu) / np.sqrt(var + 1e-5) * g.data + b.data)
    w = np.random.default_rng(3).standard_normal(y.shape)
    (y * nn.Tensor(w)).sum().backward()
    xs, gs = leaf((300, 256), 0), nn.Tensor(g.data, requires_grad=True)
    for rows in (slice(0, 150), slice(150, 300)):  # unthreaded halves give the same grads
        part = nn.Tensor(xs.data[rows], requires_grad=True)
        (nn.layer_norm(part, gs, nn.Tensor(b.data)) * nn.Tensor(w[rows])).sum().backward()
        assert np.allclose(part.grad, x.grad[rows])
    assert np.allclose(gs.grad, g.grad)


def test_layer_norm_without_input_grad():
    x, g = nn.Tensor(np.arange(6.0).reshape(2, 3)), leaf((3,), 0)
    nn.layer_norm(x, g).sum().backward()
    assert x.grad is None and g.grad is not None


@PROPS
@given(SEEDS, st.booleans())
def test_rms_norm_gradcheck(seed, gain):
    x = leaf((2, 4), seed)
    if gain:
        check(nn.rms_norm, x, leaf((4,), seed + 1))
    else:
        check(nn.rms_norm, x)
    y = nn.rms_norm(x, eps=0.0).data
    assert np.allclose((y * y).mean(-1), 1)


def test_rms_norm_without_input_grad():
    x, g = nn.Tensor(np.ones((2, 3))), leaf((3,), 0)
    nn.rms_norm(x, g).sum().backward()
    assert x.grad is None and g.grad is not None


@PROPS
@given(SEEDS, st.booleans())
def test_attention_gradcheck(seed, masked):
    q, k, v = leaf((2, 3, 4), seed), leaf((2, 5, 4), seed + 1), leaf((2, 5, 2), seed + 2)
    mask = np.random.default_rng(seed).random((3, 5)) < 0.4 if masked else None
    if mask is not None:
        mask[:, 0] = False
    check(lambda q, k, v: nn.scaled_dot_product_attention(q, k, v, mask), q, k, v)
    s = q.data @ k.data.transpose(0, 2, 1) / 2.0
    if mask is not None:
        s = np.where(mask, -np.inf, s)
    p = np.exp(s - s.max(-1, keepdims=True))
    ref = (p / p.sum(-1, keepdims=True)) @ v.data
    assert np.allclose(nn.scaled_dot_product_attention(q, k, v, mask).data, ref)


def test_attention_threaded_and_partial_grads():
    q, k, v = leaf((8, 64, 16), 0), leaf((8, 64, 16), 1), nn.Tensor(np.ones((8, 64, 16)))
    out = nn.scaled_dot_product_attention(q, k, v)
    assert np.allclose(out.data, 1.0)
    out.sum().backward()
    assert v.grad is None and q.grad is not None and np.allclose(q.grad, 0, atol=1e-10)


@pytest.mark.parametrize(
    ("shapes", "match"),
    [
        (((2, 3, 4), (3, 5, 4), (3, 5, 4)), "do not match"),
        (((2, 3, 4), (2, 5, 4), (2, 6, 4)), "do not match"),
        (((2, 3, 4), (2, 5, 3), (2, 5, 4)), "feature size"),
    ],
)
def test_attention_shape_errors(shapes, match):
    q, k, v = (nn.Tensor(np.zeros(s)) for s in shapes)
    with pytest.raises(ValueError, match=match):
        nn.scaled_dot_product_attention(q, k, v)


def test_attention_mask_blocking_a_row_fails():
    q = nn.Tensor(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="blocks every key"):
        nn.scaled_dot_product_attention(q, q, q, mask=np.eye(2, dtype=bool) | [[False, True]])
    with pytest.raises(ValueError, match="blocks every key"):
        nn.scaled_dot_product_attention(q, q, q, mask=np.ones((2, 2), dtype=bool))


@PROPS
@given(SEEDS, st.integers(1, 3), st.integers(1, 2))
def test_upsample(seed, scale, spatial):
    x = leaf((1, 2) + (2,) * spatial, seed)
    y = nn.upsample(x, scale)
    assert y.shape == (1, 2) + (2 * scale,) * spatial
    ref = x.data
    for axis in range(2, x.ndim):
        ref = ref.repeat(scale, axis=axis)
    assert np.array_equal(y.data, ref)
    check(lambda x: nn.upsample(x, scale), x)


@pytest.mark.parametrize(("shape", "scale"), [((1, 1, 2), 0), ((1, 1, 2), 1.5), ((1, 2), 2)])
def test_upsample_errors(shape, scale):
    with pytest.raises(ValueError):
        nn.upsample(nn.Tensor(np.zeros(shape)), scale)


# Layers -----------------------------------------------------------------------------


def test_linear_layer():
    layer = nn.Linear(3, 2, rng=0)
    check_module(layer, leaf((4, 3), 1))
    assert nn.Linear(3, 2, bias=False, rng=0).bias is None
    custom = nn.Linear(3, 2, rng=0, init=lambda shape, rng: np.ones(shape))
    assert (custom.weight.data == 1).all()
    assert np.array_equal(nn.Linear(3, 2, rng=5).weight.data, nn.Linear(3, 2, rng=5).weight.data)


def test_embedding():
    emb = nn.Embedding(5, 3, rng=0)
    ids = np.array([[0, 4], [4, 4]])
    out = emb(ids)
    assert np.array_equal(out.data, emb.weight.data[ids])
    out.sum().backward()
    assert np.array_equal(emb.weight.grad[:, 0], [1, 0, 0, 0, 3])
    assert emb(np.zeros(0, dtype=int)).shape == (0, 3)
    with pytest.raises(ValueError, match="in \\[0, 5\\)"):
        emb(np.array([5]))
    with pytest.raises(ValueError, match="in \\[0, 5\\)"):
        emb(np.array([-1]))
    with pytest.raises(TypeError):
        emb(np.array([1.0]))


def test_norm_layers():
    check_module(nn.LayerNorm(4), leaf((3, 4), 0))
    check_module(nn.RMSNorm(4), leaf((3, 4), 0))
    for cls in (nn.LayerNorm, nn.RMSNorm):
        with pytest.raises(ValueError):
            cls(4, eps=0.0)


def _conv_reference(x, w, b, stride, pad):
    """A direct loop over output positions (the textbook definition)."""
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    O, _, k, _ = w.shape
    OH, OW = (x.shape[2] - k) // stride + 1, (x.shape[3] - k) // stride + 1
    out = np.zeros((x.shape[0], O, OH, OW))
    for i in range(OH):
        for j in range(OW):
            patch = x[:, :, i * stride : i * stride + k, j * stride : j * stride + k]
            out[:, :, i, j] = np.einsum("bchw,ochw->bo", patch, w) + b
    return out


@pytest.mark.parametrize(("stride", "pad"), [(1, 0), (2, 1)])
def test_conv2d(stride, pad):
    conv = nn.Conv2d(2, 3, 3, stride=stride, padding=pad, rng=0)
    conv.bias.data[:] = [0.1, -0.2, 0.3]
    x = leaf((2, 2, 5, 5), 1)
    ref = _conv_reference(x.data, conv.weight.data, conv.bias.data, stride, pad)
    assert np.allclose(conv(x).data, ref)
    check_module(conv, x)


def test_conv_errors_and_no_bias():
    assert nn.Conv2d(1, 1, 2, bias=False).bias is None
    with pytest.raises(ValueError, match="expected input"):
        nn.Conv2d(2, 3, 3)(nn.Tensor(np.zeros((1, 1, 5, 5))))
    with pytest.raises(ValueError, match="larger"):
        nn.Conv2d(1, 1, 3)(nn.Tensor(np.zeros((1, 1, 2, 2))))
    with pytest.raises(ValueError, match="expected input"):
        nn.Conv1d(1, 1, 3)(nn.Tensor(np.zeros((1, 5))))
    assert nn.Conv1d(1, 1, 2, bias=False).bias is None


def test_conv1d():
    conv = nn.Conv1d(2, 3, 3, stride=2, padding=1, rng=0)
    x = leaf((2, 2, 7), 1)
    w4 = conv.weight.data[:, :, None, :]
    xp = x.data[:, :, None, :]
    ref = np.zeros((2, 3, 4))
    padded = np.pad(xp, ((0, 0), (0, 0), (0, 0), (1, 1)))
    for j in range(4):
        ref[:, :, j] = np.einsum("bchw,ochw->bo", padded[..., 2 * j : 2 * j + 3], w4)
    assert np.allclose(conv(x).data, ref)
    check_module(conv, x)


def test_upsample_then_conv():
    up, conv = nn.Upsample(2), nn.Conv2d(1, 2, 3, padding=1, rng=0)
    x = leaf((1, 1, 3, 3), 0)
    assert conv(up(x)).shape == (1, 2, 6, 6)
    check_module(conv, up(x))
    check(lambda x: up(x), x)


def test_dropout_modes():
    drop = nn.Dropout(0.5, rng=0)
    x = nn.Tensor(np.ones(1000))
    y = drop(x).data
    assert set(np.unique(y)) <= {0.0, 2.0} and 0.4 < (y == 0).mean() < 0.6
    assert drop.eval()(x) is x
    with pytest.raises(ValueError, match="below 1"):
        nn.Dropout(1.0)


def test_lstm_cell():
    cell = nn.LSTMCell(3, 2, rng=0)
    assert np.array_equal(cell.bias.data, [0, 0, 1, 1, 0, 0, 0, 0])
    x = leaf((2, 3), 1)
    h, c = cell(x)
    z = x.data @ cell.weight_x.data + cell.bias.data
    sig = lambda a: 1 / (1 + np.exp(-a))  # noqa: E731
    c_ref = sig(z[:, :2]) * np.tanh(z[:, 4:6])
    assert np.allclose(c.data, c_ref)
    assert np.allclose(h.data, sig(z[:, 6:]) * np.tanh(c_ref))
    check_module(cell, x, out=lambda hc: hc[0] * 2 + hc[1])


def test_lstm_cell_state_gradcheck():
    cell = nn.LSTMCell(3, 2, rng=0)

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = cell

        def forward(self, x, h, c):
            h, c = self.cell(x, (h, c))
            return h * 2 + c

    check_module(Wrap(), leaf((2, 3), 1), leaf((2, 2), 2), leaf((2, 2), 3))


def test_gru_cell():
    cell = nn.GRUCell(3, 2, rng=0)
    x = leaf((2, 3), 1)
    h = cell(x)
    zx = x.data @ cell.weight_x.data
    sig = lambda a: 1 / (1 + np.exp(-a))  # noqa: E731
    z = sig(zx[:, 2:4])
    n = np.tanh(zx[:, 4:])
    assert np.allclose(h.data, (1 - z) * n)
    check_module(cell, x)
    check_module(cell, x, leaf((2, 2), 2))


@pytest.mark.parametrize("activation", ["gelu", "relu", "sigmoid", "silu", "tanh"])
def test_mlp(activation):
    mlp = nn.MLP([3, 4, 2], activation=activation, rng=0)
    assert [n for n, _ in mlp.named_parameters()][0] == "layers.0.weight"
    check_module(mlp, leaf((2, 3), 1))
    assert nn.MLP([3, 2], bias=False).num_parameters() == 6


def test_mlp_errors():
    with pytest.raises(ValueError, match="at least"):
        nn.MLP([3])
    with pytest.raises(ValueError, match="activation"):
        nn.MLP([3, 2], activation="swish")


# Average pooling, transposed convolution, batch normalization ------------------------


def test_avg_pool():
    x = leaf((2, 3, 4, 6), 0)
    blocks = x.data.reshape(2, 3, 2, 2, 3, 2)
    assert np.allclose(nn.avg_pool(x).data, blocks.mean(axis=(3, 5)))
    assert nn.avg_pool(leaf((1, 2, 6), 0), 3).shape == (1, 2, 2)
    check(nn.avg_pool, x)
    with pytest.raises(ValueError, match="size must be"):
        nn.avg_pool(x, 0)
    with pytest.raises(ValueError, match="spatial"):
        nn.avg_pool(leaf((2, 3), 0))
    with pytest.raises(ValueError, match="divide"):
        nn.avg_pool(x, 4)


@pytest.mark.parametrize("stride, padding", [(1, 0), (2, 1), (3, 0)])
def test_conv_transpose_is_the_adjoint_of_conv(stride, padding):
    up = nn.ConvTranspose2d(2, 3, 4, stride, padding, bias=False, rng=0)
    down = nn.Conv2d(3, 2, 4, stride, padding, bias=False, rng=0)
    down.weight.data[...] = up.weight.data
    y = leaf((2, 2, 3, 4), 1)
    out = up(y)
    assert out.shape[2:] == tuple((n - 1) * stride - 2 * padding + 4 for n in (3, 4))
    x = leaf(out.shape, 2)
    # <conv(x), y> = <x, conv_transpose(y)>
    assert abs((down(x).data * y.data).sum() - (x.data * out.data).sum()) < 1e-10


def test_conv_transpose_gradcheck_and_errors():
    check_module(nn.ConvTranspose2d(2, 2, 3, stride=2, padding=1, rng=0), leaf((1, 2, 2, 3), 0))
    with pytest.raises(ValueError, match="expected input"):
        nn.ConvTranspose2d(2, 1, 3)(leaf((1, 3, 2, 2), 0))
    with pytest.raises(ValueError, match="no output"):
        nn.ConvTranspose2d(1, 1, 1, padding=1)(leaf((1, 1, 2, 2), 0))


def test_batch_norm_modes_and_gradcheck():
    x = leaf((4, 2, 3), 0)
    bn = nn.BatchNorm(2, momentum=1.0)
    y = bn(x).data
    assert np.allclose(y.mean(axis=(0, 2)), 0) and np.allclose(y.var(axis=(0, 2)), 1, atol=1e-4)
    assert np.allclose(bn.running_mean, x.data.mean(axis=(0, 2)))
    assert np.allclose(bn.running_var, x.data.var(axis=(0, 2)))
    assert np.allclose(bn.eval()(x).data, y)
    assert sorted(bn.state_dict()) == ["bias", "gain"]
    check_module(nn.BatchNorm(2), x)
