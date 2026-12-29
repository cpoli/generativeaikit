"""Optimizers against hand-computed updates, schedules, the training loop and threading."""

import math

import numpy as np
import pytest

import generativeaikit as lk
from generativeaikit.neural import utils

nn = lk.neural


def param(values, grad=None):
    t = nn.Tensor(np.array(values, dtype=float), requires_grad=True)
    t.grad = None if grad is None else np.array(grad, dtype=float)
    return t


# Optimizers -------------------------------------------------------------------------


def test_sgd_momentum_and_weight_decay():
    p = param([1.0], [0.5])
    opt = nn.SGD([p], lr=0.1, momentum=0.9, weight_decay=0.1)
    opt.step()  # g = 0.5 + 0.1 = 0.6, v = 0.6
    assert abs(p.data[0] - 0.94) < 1e-12
    p.grad = np.array([0.5])
    opt.step()  # g = 0.5 + 0.094, v = 0.9 * 0.6 + 0.594
    assert abs(p.data[0] - (0.94 - 0.1 * (0.54 + 0.594))) < 1e-12
    plain = param([1.0], [2.0])
    nn.SGD([plain], lr=0.1).step()
    assert abs(plain.data[0] - 0.8) < 1e-12


def test_adam_first_step_is_lr_sign_and_skips_missing_grads():
    p, q = param([1.0, -2.0], [3.0, -0.001]), param([5.0])
    opt = nn.Adam([p, q], lr=0.1)
    opt.step()
    assert np.allclose(p.data, [0.9, -1.9], atol=1e-6) and q.data[0] == 5.0
    assert opt.t == 1 and opt.steps == [1, 0]
    opt.zero_grad()
    assert p.grad is None


def test_adam_matches_algorithm_1():
    rng = np.random.default_rng(0)
    grads = rng.standard_normal((5, 3))
    p = param(np.ones(3))
    opt = nn.Adam([p], lr=0.01, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.1)
    x, m, v = np.ones(3), np.zeros(3), np.zeros(3)
    for n, g in enumerate(grads, start=1):
        p.grad = g.copy()
        opt.step()
        g = g + 0.1 * x
        m = 0.8 * m + 0.2 * g
        v = 0.9 * v + 0.1 * g * g
        x = x - 0.01 * (m / (1 - 0.8**n)) / (np.sqrt(v / (1 - 0.9**n)) + 1e-6)
    assert np.allclose(p.data, x)


def test_adamw_decouples_decay():
    p = param([1.0], [0.0])
    nn.AdamW([p], lr=0.1, weight_decay=0.5).step()
    assert abs(p.data[0] - 0.95) < 1e-12  # zero gradient: only the decay moves it
    q = param([1.0], [0.0])
    nn.AdamW([q], lr=0.1, weight_decay=0.0).step()
    assert q.data[0] == 1.0


@pytest.mark.parametrize(
    ("make", "error"),
    [
        (lambda p: nn.SGD([], lr=0.1), ValueError),
        (lambda p: nn.SGD([np.zeros(1)], lr=0.1), TypeError),
        (lambda p: nn.SGD([p], lr=0.0), ValueError),
        (lambda p: nn.SGD([p], momentum=1.5), ValueError),
        (lambda p: nn.SGD([p], weight_decay=-1.0), ValueError),
        (lambda p: nn.SGD([p], weight_decay=float("nan")), ValueError),
        (lambda p: nn.SGD([p], weight_decay=True), TypeError),
        (lambda p: nn.Adam([p], betas=(0.9,)), ValueError),
        (lambda p: nn.Adam([p], betas=(0.9, 1.0)), ValueError),
        (lambda p: nn.Adam([p], eps=0.0), ValueError),
        (lambda p: nn.AdamW([p], weight_decay="0.1"), TypeError),
    ],
)
def test_optimizer_errors(make, error):
    with pytest.raises(error):
        make(param([1.0]))


def test_base_optimizer_has_no_update():
    p = param([1.0], [1.0])
    with pytest.raises(NotImplementedError):
        nn.Optimizer([p], lr=0.1).step()


def test_clip_grad_norm():
    a, b, c = param([0.0], [3.0]), param([0.0], [4.0]), param([0.0])
    assert nn.clip_grad_norm([a, b, c], 1.0) == 5.0
    assert np.allclose([a.grad[0], b.grad[0]], [0.6, 0.8])
    assert abs(nn.clip_grad_norm([a, b], 2.0) - 1.0) < 1e-9
    assert np.allclose([a.grad[0], b.grad[0]], [0.6, 0.8])  # under the limit: unchanged
    with pytest.raises(ValueError):
        nn.clip_grad_norm([a], 0.0)


# Schedules --------------------------------------------------------------------------


def test_schedules():
    assert nn.constant(7, 0.1) == 0.1
    assert [nn.linear_warmup(s, 1.0, 4) for s in range(5)] == [0.25, 0.5, 0.75, 1.0, 1.0]
    values = [nn.cosine(s, 1.0, 4) for s in range(6)]
    assert np.allclose(
        values,
        [1.0, 0.5 + 0.5 * math.cos(math.pi / 4), 0.5, 0.5 - 0.5 * math.cos(math.pi / 4), 0.0, 0.0],
    )
    warm = [nn.cosine(s, 2.0, 6, warmup=2, min_lr=0.5) for s in range(7)]
    assert np.allclose(warm[:3], [1.0, 2.0, 2.0]) and warm[-1] == 0.5
    assert nn.cosine(4, 2.0, 6, warmup=2, min_lr=0.5) == 0.5 + 0.75 * (1 + math.cos(math.pi / 2))


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: nn.constant(-1, 0.1), ValueError),
        (lambda: nn.constant(0, 0.0), ValueError),
        (lambda: nn.linear_warmup(0, 0.1, 0), ValueError),
        (lambda: nn.cosine(0, 1.0, 4, warmup=4), ValueError),
        (lambda: nn.cosine(0, 1.0, 4, min_lr=None), TypeError),
        (lambda: nn.cosine(0, 1.0, 4, min_lr=True), TypeError),
        (lambda: nn.cosine(0, 1.0, 4, min_lr=2.0), ValueError),
        (lambda: nn.cosine(0, 1.0, 4, min_lr=-0.1), ValueError),
    ],
)
def test_schedule_errors(call, error):
    with pytest.raises(error):
        call()


# Training loop ----------------------------------------------------------------------


class Line(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = param([0.0])

    def forward(self, x):
        return self.w * nn.Tensor(x)


def mse(model, batch):
    x, y = batch
    d = model(x) - nn.Tensor(y)
    return (d * d).mean()


def draw(rng):
    x = rng.standard_normal(16)
    return x, 3.0 * x


def test_train_fits_a_line_and_records():
    model = Line().eval()
    res = nn.train(model, draw, mse, nn.SGD(model.parameters(), lr=0.1), steps=50, log_every=20)
    assert abs(model.w.data[0] - 3.0) < 1e-3 and not model.training
    assert res.losses.shape == res.lrs.shape == res.grad_norms.shape == (50,)
    assert np.array_equal(res.log_steps, [20, 40, 50])
    assert np.allclose(
        res.log_losses, [res.losses[:20].mean(), res.losses[20:40].mean(), res.losses[40:].mean()]
    )
    assert res.losses[-1] < 1e-5 * res.losses[0] and res.seconds_per_step > 0
    with pytest.raises(AttributeError):
        res.seconds = 0.0  # frozen
    again = nn.train(Line(), draw, mse, nn.SGD([param([0.0])], lr=0.1), steps=3)
    model2 = Line()
    same = nn.train(model2, draw, mse, nn.SGD(model2.parameters(), lr=0.1), steps=50, log_every=20)
    assert np.array_equal(same.losses, res.losses) and again.losses.shape == (3,)


def test_train_schedule_clip_and_iterable():
    model = Line()
    batches = [draw(np.random.default_rng(i)) for i in range(4)]
    opt = nn.Adam(model.parameters(), lr=1.0)
    res = nn.train(model, iter(batches), mse, opt, 4, schedule=lambda s: 0.1 * (s + 1), clip=0.5)
    assert np.allclose(res.lrs, [0.1, 0.2, 0.3, 0.4])
    assert res.grad_norms[0] > 0.5 and abs(np.linalg.norm(model.w.grad) - 0.5) < 1e-9
    with pytest.raises(ValueError, match="ran out after 4"):
        nn.train(model, batches, mse, opt, 5)


def test_train_errors_restore_mode():
    model = Line()
    opt = nn.SGD(model.parameters())
    with pytest.raises(TypeError, match="Module"):
        nn.train(object(), draw, mse, opt, 1)
    with pytest.raises(TypeError, match="Optimizer"):
        nn.train(model, draw, mse, object(), 1)
    with pytest.raises(ValueError):
        nn.train(model, draw, mse, opt, 1, clip=0.0)
    model.eval()
    with pytest.raises(FloatingPointError, match="step 0"):
        nn.train(model, draw, lambda m, b: nn.Tensor(np.nan), opt, 1)
    assert not model.training


# Threading helpers ------------------------------------------------------------------


def test_threaded_slices_split_and_small(monkeypatch):
    seen = []
    utils.threaded_slices(seen.append, 10, work=10)
    assert seen == [slice(0, 10)]
    x = np.random.default_rng(0).standard_normal(100_000)
    out = np.empty_like(x)
    utils.threaded_slices(lambda r: np.tanh(x[r], out=out[r]), x.size, work=x.size)
    assert np.array_equal(out, np.tanh(x))
    if utils._THREADS > 1:
        seen.clear()
        utils.threaded_slices(seen.append, 10, work=1 << 20)
        assert len(seen) > 1 and sum(s.stop - s.start for s in seen if s.stop <= 10) <= 10
    monkeypatch.setattr(utils, "_THREADS", 1)
    seen.clear()
    utils.threaded_slices(seen.append, 10, work=1 << 20)
    assert seen == [slice(0, 10)]
    monkeypatch.setattr(utils, "_THREADS", 3)
    seen.clear()
    utils.threaded_slices(seen.append, 1, work=1 << 20)
    assert seen == [slice(0, 1)]
    utils.threaded_slices(seen.append, 7, work=1 << 20)
    # Pool threads finish in any order; only the set of slices is fixed.
    assert sorted(seen[1:], key=lambda s: s.start) == [slice(0, 3), slice(3, 6), slice(6, 9)]


def test_threaded_ufunc():
    x = np.random.default_rng(0).standard_normal((300, 400))
    assert np.array_equal(utils.threaded_ufunc(np.exp, x), np.exp(x))
    out = np.empty_like(x)
    assert utils.threaded_ufunc(np.tanh, x, out=out) is out
    view = x[:, ::2]  # not contiguous
    assert np.array_equal(utils.threaded_ufunc(np.exp, view), np.exp(view))


def test_as_rng():
    g = np.random.default_rng(0)
    assert utils.as_rng(g) is g
    assert utils.as_rng(3).random() == np.random.default_rng(3).random()
    with pytest.raises(TypeError):
        utils.as_rng("seed")


def test_recycled_empty_reuses_memory_only_when_every_view_is_gone(monkeypatch):
    monkeypatch.setattr(utils, "_IDLE", {})
    monkeypatch.setattr(utils, "_idle_bytes", 0)
    shape = (512, 512)  # 2 MiB
    views = [
        lambda a: a[3:].reshape(-1)[5:],
        lambda a: a.T,
        lambda a: a.view(np.int64),
        lambda a: np.broadcast_to(a, (2, *shape)),
        lambda a: np.lib.stride_tricks.sliding_window_view(a, 3, axis=0),
        lambda a: memoryview(a),
        lambda a: nn.Tensor(a).reshape(-1).data,
    ]
    for make in views:
        a = utils.recycled_empty(shape)
        view = make(a)
        del a
        assert not utils._IDLE.get(1 << 21)
        del view
        assert len(utils._IDLE[1 << 21]) == 1
        assert utils._idle_bytes == 1 << 21
        a = utils.recycled_empty(shape)
        assert utils._idle_bytes == 0
        del a


def test_recycled_empty_small_arrays_and_cap(monkeypatch):
    monkeypatch.setattr(utils, "_IDLE", {})
    monkeypatch.setattr(utils, "_idle_bytes", 0)
    monkeypatch.setattr(utils, "_RECYCLE_CAP", 3 << 20)
    small = utils.recycled_empty((4, 4), np.float32)
    assert small.shape == (4, 4) and small.dtype == np.float32
    del small
    assert not utils._IDLE
    for mib, kept in [(2, {2}), (3, {3}), (4, set())]:  # a full pool is emptied first
        a = utils.recycled_empty((mib << 17,))
        del a
        assert {n >> 20 for n in utils._IDLE} == kept


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.int64])
def test_row_lookup_gradient_matches_add_at(dtype):
    rng = np.random.default_rng(0)
    x = nn.Tensor(rng.normal(size=(300, 5)), requires_grad=True)  # more rows than uint8 holds
    index = rng.integers(0, 100, (6, 40)).astype(dtype)
    if dtype != np.uint8:
        index[0] -= 100
    g = rng.normal(size=(6, 40, 5))
    x[index].backward(g)
    expected = np.zeros(x.shape)
    np.add.at(expected, index, g)
    assert np.array_equal(x.grad, expected)
