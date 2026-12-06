"""Tests for the engine RNNs, hand-written BPTT and gradient-flow measurements."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit import recurrent as rc
from generativeaikit.recurrent.utils.tasks import latch_task

FIELDS = ("W_x", "W_h", "b", "W_y", "c")


def _elman_like(p: rc.RNNParams) -> rc.RecurrentNet:
    """A RecurrentNet whose Elman weights are copied from ``p``."""
    V, H = p.W_x.shape
    m = rc.RecurrentNet(V, H, "elman")
    m.cell.weight_x.data = p.W_x.copy()
    m.cell.weight_h.data = p.W_h.copy()
    m.cell.bias.data = p.b.copy()
    m.readout.weight.data = p.W_y.copy()
    m.readout.bias.data = p.c.copy()
    return m


def test_elman_cell_is_tanh_of_affine_map() -> None:
    cell = rc.ElmanCell(3, 2, rng=1)
    x, h = np.array([[0.5, -1.0, 2.0]]), np.array([[0.1, -0.3]])
    out = cell(nn.Tensor(x), nn.Tensor(h)).data
    ref = np.tanh(x @ cell.weight_x.data + h @ cell.weight_h.data + cell.bias.data)
    assert np.allclose(out, ref)
    assert cell(nn.Tensor(x)).shape == (1, 2)


def test_elman_cell_gradcheck() -> None:
    cell = rc.ElmanCell(3, 2, rng=0)
    x = nn.Tensor(np.random.default_rng(0).normal(size=(2, 3)), requires_grad=True)
    assert nn.gradcheck(lambda a: cell(a).sum(), [x]).passed


def test_engine_elman_matches_numpy_forward() -> None:
    p = rc.init_rnn(5, 6, seed=2)
    x = np.array([0, 3, 1, 4, 2])
    hs, logits = rc.rnn_forward(p, x)
    m = _elman_like(p)
    out = m(x[None])
    assert np.allclose(m.hidden_states[0], hs)
    assert np.allclose(out.data[0], logits)


@pytest.mark.parametrize("kind", rc.KINDS)
def test_recurrent_net_shapes_and_learning(kind: str) -> None:
    ids = np.tile(np.arange(4), 8)
    m = rc.RecurrentNet(4, 8, kind, seed=0)
    opt = nn.Adam(m.parameters(), lr=0.05)
    first = last = 0.0
    for step in range(40):
        opt.zero_grad()
        loss = rc.sequence_loss(m(ids[None, :-1]), ids[None, 1:])
        loss.backward()
        opt.step()
        first = loss.item() if step == 0 else first
        last = loss.item()
    assert last < 0.3 * first
    assert m.hidden_states.shape == (1, 31, 8)


def test_recurrent_net_validation() -> None:
    with pytest.raises(ValueError, match="kind"):
        rc.RecurrentNet(4, 8, "transformer")
    m = rc.RecurrentNet(4, 8, "gru")
    with pytest.raises(ValueError, match="2D"):
        m(np.zeros(3, dtype=np.int64))
    with pytest.raises(ValueError, match="ids"):
        m(np.full((1, 2), 4))


def test_sequence_loss_ignores_masked_positions() -> None:
    logits = nn.Tensor(np.log(np.array([[[0.5, 0.5], [0.9, 0.1]]])))
    y = np.array([[0, 1]])
    assert abs(rc.sequence_loss(logits, y).item() - (np.log(2) + np.log(10)) / 2) < 1e-10
    assert abs(rc.sequence_loss(logits, y, np.array([[True, False]])).item() - np.log(2)) < 1e-10


def test_seq2seq_learns_copy_and_reverses_source() -> None:
    rng = np.random.default_rng(0)
    src = rng.integers(0, 4, size=(64, 3))
    m = rc.Seq2Seq(4, 16, kind="gru", seed=0)
    opt = nn.Adam(m.parameters(), lr=0.05)
    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss = m.loss(src, src)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
    assert m.translate(src, 3).shape == (64, 3)
    r = rc.Seq2Seq(4, 8, kind="elman", reverse_source=True, seed=3)
    f = rc.Seq2Seq(4, 8, kind="elman", seed=3)
    assert np.allclose(r.encode(src).data, f.encode(src[:, ::-1].copy()).data)
    with pytest.raises(ValueError):
        m.translate(src, 0)


def test_bptt_matches_engine_autodiff() -> None:
    p = rc.init_rnn(4, 6, seed=1, scale=1.2)
    x = np.array([0, 1, 2, 3, 1, 0, 2])
    y = np.roll(x, -1)
    res = rc.bptt(p, x, y)
    m = _elman_like(p)
    loss = rc.sequence_loss(m(x[None]), y[None])
    loss.backward()
    assert abs(loss.item() - res.loss) < 1e-10
    engine = [m.cell.weight_x, m.cell.weight_h, m.cell.bias, m.readout.weight, m.readout.bias]
    for t, f in zip(engine, FIELDS, strict=True):
        assert np.allclose(t.grad, getattr(res.grads, f))


def test_bptt_matches_central_differences_with_initial_state() -> None:
    p = rc.init_rnn(3, 4, seed=4)
    x, y = np.array([0, 2, 1, 1]), np.array([2, 1, 1, 0])
    h0 = np.full(4, 0.3)
    g = rc.bptt(p, x, y, h0=h0).grads.W_h
    eps = 1e-6
    for i, j in [(0, 0), (1, 3), (3, 2)]:
        Wp, Wm = p.W_h.copy(), p.W_h.copy()
        Wp[i, j] += eps
        Wm[i, j] -= eps
        lp = rc.bptt(rc.RNNParams(p.W_x, Wp, p.b, p.W_y, p.c), x, y, h0=h0).loss
        lm = rc.bptt(rc.RNNParams(p.W_x, Wm, p.b, p.W_y, p.c), x, y, h0=h0).loss
        assert abs((lp - lm) / (2 * eps) - g[i, j]) < 1e-7


def test_truncated_bptt() -> None:
    p = rc.init_rnn(4, 5, seed=0)
    x = np.array([0, 1, 2, 3, 0, 1])
    y = np.roll(x, -1)
    full = rc.bptt(p, x, y)
    long = rc.bptt(p, x, y, truncate=len(x))
    for f in FIELDS:
        assert np.allclose(getattr(full.grads, f), getattr(long.grads, f))
    one = rc.bptt(p, x, y, truncate=1)
    # with one step, W_h sees only h_{t-1} times the local error at t
    hs = full.hidden
    prev = np.vstack([np.zeros(5), hs[:-1]])
    pr = np.exp(hs @ p.W_y + p.c)
    pr /= pr.sum(axis=1, keepdims=True)
    pr[np.arange(6), y] -= 1.0
    dz = (pr / 6) @ p.W_y.T * (1 - hs**2)
    assert np.allclose(one.grads.W_h, prev.T @ dz)
    assert not np.allclose(one.grads.W_h, full.grads.W_h)


def test_bptt_validation() -> None:
    p = rc.init_rnn(3, 4)
    with pytest.raises(ValueError, match="same length"):
        rc.bptt(p, np.array([0, 1]), np.array([1]))
    with pytest.raises(ValueError, match="1D"):
        rc.bptt(p, np.array([[0]]), np.array([1]))
    with pytest.raises(ValueError, match="lie in"):
        rc.bptt(p, np.array([5]), np.array([1]))
    with pytest.raises(ValueError):
        rc.bptt(p, np.array([0]), np.array([1]), truncate=0)
    with pytest.raises(ValueError, match="longer"):
        rc.train_bptt(p, np.array([0, 1, 2]), steps=1, seq_len=3)


def test_train_bptt_learns_a_cycle_and_clips() -> None:
    ids = np.tile(np.arange(4), 20)
    p0 = rc.init_rnn(4, 8, seed=0)
    p, losses = rc.train_bptt(p0, ids, steps=150, seq_len=8, lr=0.5, truncate=3)
    assert losses[-10:].mean() < 0.2 * losses[:10].mean()
    assert not np.allclose(p.W_h, p0.W_h)
    # a tiny clip bounds every update
    p1, _ = rc.train_bptt(p0, ids, steps=1, seq_len=8, lr=1.0, clip=1e-3)
    step = np.sqrt(sum(float(((getattr(p1, f) - getattr(p0, f)) ** 2).sum()) for f in FIELDS))
    assert step <= 1e-3 + 1e-12


def test_jacobian_norms_match_finite_differences() -> None:
    p = rc.init_rnn(3, 4, seed=5, scale=1.1)
    x = np.array([0, 1, 2, 0, 1])
    g = rc.rnn_jacobian_flow(p, x)
    assert g.lags.tolist() == [1, 2, 3, 4]
    # perturb h_{T-1-lag} and run the remaining steps
    hs, _ = rc.rnn_forward(p, x)
    lag = 3
    s0 = len(x) - 1 - lag
    J = np.empty((4, 4))
    for i in range(4):
        e = np.zeros(4)
        e[i] = 1e-6
        hp, _ = rc.rnn_forward(p, x[s0 + 1 :], hs[s0] + e)
        hm, _ = rc.rnn_forward(p, x[s0 + 1 :], hs[s0] - e)
        J[:, i] = (hp[-1] - hm[-1]) / 2e-6
    assert abs(np.linalg.norm(J, 2) - g.norms[lag - 1]) < 1e-6


def test_small_recurrent_weights_vanish_and_large_explode_in_the_linear_regime() -> None:
    small = rc.jacobian_norms(0.5 * np.eye(3), np.zeros((20, 3)))
    big = rc.jacobian_norms(1.5 * np.eye(3), np.zeros((20, 3)))
    assert np.allclose(small.norms, 0.5**small.lags)
    assert np.allclose(big.norms, 1.5**big.lags)
    with pytest.raises(ValueError):
        rc.jacobian_norms(np.eye(2), np.zeros((1, 2)))


def test_state_gradient_flow_last_step_is_readout_gradient() -> None:
    x, y = latch_task(4, 6, seed=0)
    m = rc.RecurrentNet(4, 5, "elman", n_out=2, seed=1)
    g = rc.state_gradient_flow(m, x, y)
    with nn.no_grad():
        logits = m(x).data[:, -1]
    pr = np.exp(logits - logits.max(axis=1, keepdims=True))
    pr /= pr.sum(axis=1, keepdims=True)
    pr[np.arange(4), y] -= 1.0
    assert abs(g.norms[0] - np.linalg.norm((pr / 4) @ m.readout.weight.data.T)) < 1e-10
    assert g.lags.tolist() == list(range(6))


def test_state_gradient_flow_handles_states_without_gradient() -> None:
    m = rc.RecurrentNet(4, 3, "elman", n_out=2, seed=0)
    m.cell.weight_h.data[...] = 0.0
    m.cell.weight_h.requires_grad = False
    x, y = latch_task(2, 4, seed=1)
    g = rc.state_gradient_flow(m, x, y)
    assert g.norms[0] > 0 and np.all(g.norms[1:] == 0.0)


def test_latch_task() -> None:
    x, y = latch_task(5, 7, seed=2)
    assert x.shape == (5, 7) and np.all(x[:, 0] == y)
    assert set(np.unique(x[:, 1:])) <= {2, 3}
