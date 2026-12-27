"""Every op: the forward pass against NumPy or a closed form, the VJP against gradcheck."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import generativeaikit as lk

nn = lk.neural

PROPS = settings(max_examples=20, deadline=None)
SEEDS = st.integers(0, 2**32 - 1)
SHAPES = hnp.array_shapes(min_dims=0, max_dims=3, min_side=1, max_side=3)
NONEMPTY = hnp.array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=3)
PAIRS = hnp.mutually_broadcastable_shapes(num_shapes=2, min_dims=0, max_dims=3, max_side=3)
TRIPLES = hnp.mutually_broadcastable_shapes(num_shapes=3, min_dims=0, max_dims=3, max_side=3)
STRICT = {"over": "raise", "divide": "raise", "invalid": "raise"}


def leaf(shape, seed, low=None):
    """A float64 leaf: standard normal, or uniform on [low, low + 1.5] when ``low`` is set."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal(shape) if low is None else rng.uniform(low, low + 1.5, shape)
    return nn.Tensor(data, requires_grad=True)


def check(fn, *inputs):
    result = nn.gradcheck(fn, list(inputs))
    assert result.passed, (result.max_abs_error, result.max_rel_error)


def axes(ndim):
    """An ``axis`` argument for a reduction over ``ndim`` dimensions."""
    unique = st.lists(
        st.integers(-ndim, ndim - 1), min_size=1, max_size=ndim, unique_by=lambda a: a % ndim
    )
    return st.one_of(st.none(), st.integers(-ndim, ndim - 1), unique.map(tuple))


# --- arithmetic -------------------------------------------------------------------------

BINARY = {
    "add": (nn.add, np.add),
    "sub": (nn.sub, np.subtract),
    "mul": (nn.mul, np.multiply),
    "div": (nn.div, np.divide),
    "pow": (nn.pow, np.power),
}


@pytest.mark.parametrize("name", sorted(BINARY))
@PROPS
@given(PAIRS, SEEDS)
def test_binary_ops_broadcast_and_match_finite_differences(name, shapes, seed):
    op, ref = BINARY[name]
    sa, sb = shapes.input_shapes
    positive = name in ("div", "pow")
    a = leaf(sa, seed, low=0.5 if positive else None)
    b = leaf(sb, seed + 1, low=0.5 if positive else None)
    out = op(a, b)
    assert out.shape == shapes.result_shape
    assert np.allclose(out.data, ref(a.data, b.data))
    check(op, a, b)


@PROPS
@given(SHAPES, SEEDS)
def test_neg_matches_finite_differences(shape, seed):
    x = leaf(shape, seed)
    assert np.allclose(nn.neg(x).data, -x.data)
    check(nn.neg, x)


@pytest.mark.parametrize("exponent", [2, 3.0, 0.5, -1.5])
def test_pow_with_a_constant_exponent(exponent):
    x = leaf((2, 3), 0, low=0.5)
    assert np.allclose(nn.pow(x, exponent).data, x.data**exponent)
    check(lambda t: t**exponent, x)


def test_operators_and_reflected_operators_with_constants():
    x = leaf((2, 3), 1, low=0.5)
    c = np.random.default_rng(2).uniform(0.5, 2.0, (3,))
    cases = [
        (lambda t: t + 2.0, x.data + 2.0),
        (lambda t: 2.0 + t, 2.0 + x.data),
        (lambda t: t - c, x.data - c),
        (lambda t: c - t, c - x.data),
        (lambda t: t * 3.0, x.data * 3.0),
        (lambda t: 3.0 * t, 3.0 * x.data),
        (lambda t: t / c, x.data / c),
        (lambda t: c / t, c / x.data),
        (lambda t: -t, -x.data),
        (lambda t: 2.0**t, 2.0**x.data),
    ]
    for fn, expected in cases:
        assert np.allclose(fn(x).data, expected)
        check(fn, x)


def test_constant_operands_get_no_gradient_slot():
    x = leaf((3,), 3)
    c = nn.Tensor(np.full(3, 2.0))
    for op in (nn.add, nn.sub, nn.mul, nn.div, nn.pow):
        x.grad = None
        op(x, c).sum().backward()
        assert x.grad is not None and c.grad is None
        op(c, x).sum().backward()
        assert c.grad is None


def test_ops_on_constants_only_return_constant_tensors():
    out = nn.add(np.arange(3), 1)
    assert isinstance(out, nn.Tensor) and out.dtype == np.float64 and not out.requires_grad


# --- matmul -----------------------------------------------------------------------------


@PROPS
@given(PAIRS, st.integers(1, 3), st.integers(1, 3), st.integers(1, 3), SEEDS)
def test_batched_matmul_matches_numpy_and_finite_differences(batches, m, k, n, seed):
    ba, bb = batches.input_shapes
    a = leaf((*ba, m, k), seed)
    b = leaf((*bb, k, n), seed + 1)
    out = nn.matmul(a, b)
    assert np.allclose(out.data, a.data @ b.data)
    check(nn.matmul, a, b)


@pytest.mark.parametrize(
    ("sa", "sb"),
    [((4, 2, 3), (3, 5)), ((2, 3), (4, 3, 5)), ((2, 1, 2, 3), (4, 3, 2)), ((2, 3), (3, 2))],
)
def test_matmul_weight_sharing_layouts(sa, sb):
    a, b = leaf(sa, 4), leaf(sb, 5)
    assert np.allclose((a @ b).data, a.data @ b.data)
    assert np.allclose((a.data @ b).data, a.data @ b.data)
    check(lambda s, t: s @ t, a, b)
    check(lambda t: a.data @ t, b)


def test_matmul_rejects_vectors():
    with pytest.raises(ValueError, match="2 dimensions"):
        nn.matmul(nn.Tensor(np.ones(3)), nn.Tensor(np.ones((3, 2))))


# --- reductions -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["sum", "mean", "max"])
@PROPS
@given(st.data(), NONEMPTY, SEEDS, st.booleans())
def test_reductions_over_axes(name, data, shape, seed, keepdims):
    axis = data.draw(axes(len(shape)))
    x = leaf(shape, seed)
    op = getattr(nn, name)
    out = op(x, axis=axis, keepdims=keepdims)
    expected = getattr(np, name)(x.data, axis=axis, keepdims=keepdims)
    assert out.shape == np.shape(expected)
    assert np.allclose(out.data, expected)
    check(lambda t: op(t, axis=axis, keepdims=keepdims), x)
    method = getattr(x, name)(axis, keepdims)
    assert np.allclose(method.data, expected)


def test_max_splits_the_gradient_between_ties():
    x = nn.Tensor([[1.0, 3.0, 3.0], [2.0, 0.0, 2.0]], requires_grad=True)
    x.max(axis=1).sum().backward()
    assert np.allclose(x.grad, [[0, 0.5, 0.5], [0.5, 0, 0.5]])


def test_mean_of_everything():
    x = leaf((2, 3), 6)
    assert abs(x.mean().item() - x.data.mean()) < 1e-12
    x.mean().backward()
    assert np.allclose(x.grad, 1 / 6)


# --- shape ------------------------------------------------------------------------------


@PROPS
@given(NONEMPTY, SEEDS)
def test_reshape_round_trips_and_matches_finite_differences(shape, seed):
    x = leaf(shape, seed)
    flat = nn.reshape(x, (-1,))
    assert flat.shape == (x.size,)
    assert x.reshape(1, x.size).shape == x.reshape((1, x.size)).shape == (1, x.size)
    check(lambda t: nn.reshape(t, (x.size, 1)) * np.arange(x.size)[:, None], x)


@PROPS
@given(st.data(), NONEMPTY, SEEDS)
def test_transpose_permutes_axes(data, shape, seed):
    perm = tuple(data.draw(st.permutations(range(len(shape)))))
    x = leaf(shape, seed)
    assert np.array_equal(nn.transpose(x, perm).data, x.data.transpose(perm))
    assert np.array_equal(x.transpose(*perm).data, x.data.transpose(perm))
    assert x.transpose().shape == shape[::-1]
    weights = np.arange(x.size, dtype=float).reshape(x.data.transpose(perm).shape)
    check(lambda t: nn.transpose(t, perm) * weights, x)


@pytest.mark.parametrize(
    "index",
    [
        0,
        (slice(1, None), slice(None, None, -1)),
        (Ellipsis, None, 1),
        (slice(None), 1),
        np.array([0, 0, 2]),
        [2, 1],
        (np.array([0, 1, 1]), slice(None), np.array([1, 1, 0])),
        np.array([True, False, True]),
    ],
)
def test_getitem_basic_and_integer_array_indexing(index):
    x = leaf((3, 2, 2), 7)
    assert np.array_equal(x[index].data, x.data[index])
    weights = np.random.default_rng(8).standard_normal(x.data[index].shape)
    check(lambda t: nn.getitem(t, index) * weights, x)


def test_getitem_scatter_adds_repeated_rows():
    x = nn.Tensor(np.zeros((3, 2)), requires_grad=True)
    x[np.array([0, 0, 2, 0])].sum().backward()
    assert np.allclose(x.grad, [[3, 3], [0, 0], [1, 1]])


@pytest.mark.parametrize("name", ["concat", "stack"])
@PROPS
@given(st.data(), NONEMPTY, SEEDS)
def test_concat_and_stack(name, data, shape, seed):
    ndim = len(shape)
    axis = data.draw(
        st.integers(-ndim, ndim - 1) if name == "concat" else st.integers(-ndim - 1, ndim)
    )
    xs = [leaf(shape, seed + i) for i in range(3)]
    xs[1] = nn.Tensor(xs[1].data)  # a constant in the middle
    op, ref = (nn.concat, np.concatenate) if name == "concat" else (nn.stack, np.stack)
    out = op(xs, axis=axis)
    expected = ref([x.data for x in xs], axis=axis)
    assert np.array_equal(out.data, expected)
    weights = np.random.default_rng(seed).standard_normal(expected.shape)
    check(lambda a, b, c: op([a, b, c], axis=axis) * weights, *xs)


def test_concat_of_unequal_lengths_splits_the_gradient():
    a, b = leaf((2, 3), 9), leaf((4, 3), 10)
    check(lambda s, t: nn.concat([s, t]) * np.arange(18.0).reshape(6, 3), a, b)


# --- elementwise ------------------------------------------------------------------------


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


UNARY = {
    "exp": (np.exp, None),
    "log": (np.log, 0.3),
    "tanh": (np.tanh, None),
    "sigmoid": (lambda x: 1 / (1 + np.exp(-x)), None),
    "relu": (lambda x: np.maximum(x, 0), None),
    "gelu": (_gelu, None),
    "silu": (lambda x: x / (1 + np.exp(-x)), None),
}


@pytest.mark.parametrize("name", sorted(UNARY))
@PROPS
@given(SHAPES, SEEDS)
def test_elementwise_ops(name, shape, seed):
    ref, low = UNARY[name]
    x = leaf(shape, seed, low=low)
    op = getattr(nn, name)
    assert np.allclose(op(x).data, ref(x.data))
    check(op, x)


def test_relu_gradient_is_the_step_function():
    x = nn.Tensor([-1.0, 2.0, -3.0, 4.0], requires_grad=True)
    nn.relu(x).sum().backward()
    assert np.array_equal(x.grad, [0, 1, 0, 1])


def test_sigmoid_and_silu_are_stable_at_extremes():
    x = nn.Tensor([-1000.0, 0.0, 1000.0], requires_grad=True)
    with np.errstate(**STRICT):
        s = nn.sigmoid(x)
        nn.silu(x).sum().backward()
    assert np.allclose(s.data, [0.0, 0.5, 1.0])
    assert np.allclose(x.grad, [0.0, 0.5, 1.0])


def test_gelu_closed_form_values():
    out = nn.gelu(nn.Tensor([0.0, 10.0, -10.0])).data
    assert np.allclose(out, [0.0, 10.0, 0.0])


# --- softmax family ---------------------------------------------------------------------


@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
@PROPS
@given(st.data(), NONEMPTY, SEEDS)
def test_softmax_and_log_softmax(name, data, shape, seed):
    axis = data.draw(st.integers(-len(shape), len(shape) - 1))
    x = leaf(shape, seed)
    p = nn.softmax(x, axis=axis).data
    assert np.allclose(p.sum(axis=axis), 1.0) and (p > 0).all()
    assert np.allclose(nn.log_softmax(x, axis=axis).data, np.log(p))
    op = getattr(nn, name)
    weights = np.random.default_rng(seed).standard_normal(shape)
    check(lambda t: op(t, axis=axis) * weights, x)


@PROPS
@given(st.data(), NONEMPTY, SEEDS, st.booleans())
def test_logsumexp(data, shape, seed, keepdims):
    axis = data.draw(axes(len(shape)))
    x = leaf(shape, seed)
    expected = np.log(np.exp(x.data).sum(axis=axis, keepdims=keepdims))
    assert np.allclose(nn.logsumexp(x, axis=axis, keepdims=keepdims).data, expected)
    check(lambda t: nn.logsumexp(t, axis=axis, keepdims=keepdims), x)


def test_softmax_family_is_stable_for_huge_logits():
    x = nn.Tensor([[1000.0, 1000.0, -1000.0], [1e4, 0.0, -1e4]], requires_grad=True)
    with np.errstate(**STRICT):
        p = nn.softmax(x).data
        lp = nn.log_softmax(x).data
        lse = nn.logsumexp(x, axis=1).data
        nn.log_softmax(x).sum().backward()
    assert np.allclose(p, [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    assert np.allclose(lp[1], [0.0, -1e4, -2e4])
    assert np.allclose(lse, [1000.0 + np.log(2.0), 1e4])
    assert np.isfinite(x.grad).all()
    assert x.softmax().shape == x.log_softmax().shape == (2, 3)


def test_softmax_is_shift_invariant():
    x = leaf((2, 4), 11)
    assert np.allclose(nn.softmax(x).data, nn.softmax(x + 123.0).data)


# --- selection, masking and dropout -----------------------------------------------------


@PROPS
@given(TRIPLES, SEEDS)
def test_where_broadcasts_three_ways(shapes, seed):
    sc, sa, sb = shapes.input_shapes
    cond = np.random.default_rng(seed).random(sc) < 0.5
    a, b = leaf(sa, seed + 1), leaf(sb, seed + 2)
    out = nn.where(cond, a, b)
    assert np.array_equal(out.data, np.where(cond, a.data, b.data))
    check(lambda s, t: nn.where(cond, s, t), a, b)
    check(lambda s: nn.where(cond, s, 0.0), a)


def test_masked_fill_with_minus_infinity_gives_zero_attention():
    scores = leaf((2, 3, 3), 12)
    causal = np.triu(np.ones((3, 3), dtype=bool), k=1)
    p = nn.softmax(nn.masked_fill(scores, causal, -np.inf))
    assert np.allclose(p.data[:, causal], 0.0)
    assert np.allclose(p.data.sum(-1), 1.0)
    weights = np.random.default_rng(13).standard_normal((2, 3, 3))
    check(lambda t: nn.masked_fill(t, causal, -3.0) * weights, scores)
    scores.grad = None
    (nn.masked_fill(scores, causal, 0.0) * weights).sum().backward()
    assert np.allclose(scores.grad[:, causal], 0.0)


def test_masked_fill_keeps_the_input_shape_and_dtype():
    x = nn.Tensor(np.ones((2, 2), dtype=np.float32))
    assert nn.masked_fill(x, np.array([True, False]), 5.0).dtype == np.float32
    with pytest.raises(ValueError, match="broadcast"):
        nn.masked_fill(x, np.ones((3, 2, 2), dtype=bool), 0.0)


def test_dropout_is_inverted_and_seeded():
    x = nn.Tensor(np.ones(20_000), requires_grad=True)
    y = nn.dropout(x, 0.25, np.random.default_rng(0))
    kept = y.data != 0
    assert abs(kept.mean() - 0.75) < 0.01
    assert np.allclose(y.data[kept], 1 / 0.75)
    assert abs(y.data.mean() - 1.0) < 0.02
    again = nn.dropout(x, 0.25, np.random.default_rng(0))
    assert np.array_equal(y.data, again.data)
    y.sum().backward()
    assert np.array_equal(x.grad, y.data)


def test_dropout_gradcheck_and_identity_at_zero():
    x = leaf((3, 4), 14)
    check(lambda t: nn.dropout(t, 0.5, np.random.default_rng(1)), x)
    assert nn.dropout(x, 0.0, np.random.default_rng(1)) is x


@pytest.mark.parametrize(
    ("p", "rng", "error"),
    [
        (1.0, np.random.default_rng(0), ValueError),
        (0.5, 0, TypeError),
        (1.5, np.random.default_rng(0), ValueError),
    ],
)
def test_dropout_rejects_bad_arguments(p, rng, error):
    with pytest.raises(error):
        nn.dropout(nn.Tensor(np.ones(2)), p, rng)


# --- cross-entropy ----------------------------------------------------------------------


def test_cross_entropy_of_uniform_logits_is_log_c():
    logits = nn.Tensor(np.zeros((4, 7)), requires_grad=True)
    targets = np.array([0, 3, 6, 2])
    loss = nn.cross_entropy(logits, targets)
    assert abs(loss.item() - np.log(7)) < 1e-12
    loss.backward()
    expected = np.full((4, 7), 1 / 7)
    expected[np.arange(4), targets] -= 1
    assert np.allclose(logits.grad, expected / 4)


@PROPS
@given(st.integers(1, 3), st.integers(1, 3), st.integers(2, 4), SEEDS, st.booleans())
def test_cross_entropy_matches_log_softmax_and_finite_differences(b, t, c, seed, ignore):
    rng = np.random.default_rng(seed)
    logits = leaf((b, t, c), seed)
    targets = rng.integers(0, c, (b, t))
    ignore_index = None
    if ignore and b * t > 1:
        ignore_index = -100
        targets[0, 0] = ignore_index
    keep = targets != -100
    picked = np.take_along_axis(
        nn.log_softmax(logits).data, np.where(keep, targets, 0)[..., None], axis=-1
    )[..., 0]
    loss = nn.cross_entropy(logits, targets, ignore_index=ignore_index)
    assert abs(loss.item() + picked[keep].mean()) < 1e-10
    check(lambda z: nn.cross_entropy(z, targets, ignore_index=ignore_index), logits)


def test_cross_entropy_ignored_rows_get_zero_gradient_and_huge_logits_are_stable():
    logits = nn.Tensor(np.array([[1e4, 0.0, -1e4], [0.0, 1e4, 0.0]]), requires_grad=True)
    with np.errstate(**STRICT):
        loss = nn.cross_entropy(logits, np.array([0, -1]), ignore_index=-1)
        loss.backward()
    assert abs(loss.item()) < 1e-12
    assert np.allclose(logits.grad, 0.0)
    assert nn.cross_entropy(logits, np.array([1, 1])).item() > 1e3


@pytest.mark.parametrize(
    ("targets", "ignore_index", "error", "match"),
    [
        (np.array([0, 1, 2]), None, ValueError, "shape"),
        (np.array([0.0, 1.0]), None, TypeError, "dtype"),
        (np.array([0, 3]), None, ValueError, "range"),
        (np.array([-1, 0]), None, ValueError, "range"),
        (np.array([-1, -1]), -1, ValueError, "ignored"),
    ],
)
def test_cross_entropy_validates_targets(targets, ignore_index, error, match):
    with pytest.raises(error, match=match):
        nn.cross_entropy(nn.Tensor(np.zeros((2, 3))), targets, ignore_index=ignore_index)


# --- casting ----------------------------------------------------------------------------


def test_astype_casts_values_and_gradients():
    x = leaf((2, 3), 15)
    y = x.astype(np.float16)
    assert y.dtype == np.float16
    (y * 2.0).sum().backward()
    assert x.grad.dtype == np.float64 and np.allclose(x.grad, 2.0)
    assert nn.astype(x, np.float64) is x
    with pytest.raises(TypeError, match="dtype"):
        x.astype(np.int32)


# --- abs, leaky_relu, softplus ----------------------------------------------------------


def test_abs_leaky_relu_and_softplus_match_numpy_and_gradcheck():
    x = nn.Tensor(np.array([-800.0, -1.3, -0.2, 0.4, 2.0, 800.0]), requires_grad=True)
    with np.errstate(**STRICT):
        assert np.array_equal(nn.abs(x).data, np.abs(x.data))
        assert np.allclose(nn.leaky_relu(x, 0.1).data, np.maximum(x.data, 0.1 * x.data))
        assert np.allclose(nn.softplus(x).data, np.logaddexp(0, x.data))
    small = nn.Tensor(x.data[1:-1].copy(), requires_grad=True)
    for fn in (nn.abs, nn.leaky_relu, nn.softplus):
        check(fn, small)
        assert fn(nn.Tensor(np.ones(2, dtype=np.float32))).data.dtype == np.float32
    zero = nn.Tensor(np.zeros(1), requires_grad=True)
    nn.softplus(zero).backward(np.ones(1))
    assert abs(zero.grad[0] - 0.5) < 1e-10
