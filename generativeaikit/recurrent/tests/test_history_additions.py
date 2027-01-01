"""Tests for the breakthroughs added to the history page: theory, learning rules and cells."""

from __future__ import annotations

import math

import numpy as np
import pytest

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.recurrent.utils import tasks

rc = generativeaikit.recurrent

FIELDS = ("W_x", "W_h", "b", "W_y", "c")


# Hopfield capacity (Amit, Gutfreund and Sompolinsky, 1985)


def test_critical_load_is_the_published_value():
    assert math.isclose(rc.critical_load(), 0.138, abs_tol=5e-4)
    assert math.isclose(rc.ags_overlap(0.9999 * rc.critical_load()), 0.967, abs_tol=5e-3)


@pytest.mark.parametrize("load", [0.01, 0.05, 0.1, 0.13])
def test_ags_overlap_solves_the_original_mean_field_equations(load):
    # m = erf(m / sqrt(2 a r)), C = sqrt(2 / (pi a r)) exp(-m^2 / (2 a r)), r = 1 / (1 - C)^2,
    # iterated from perfect recall rather than through the reduced equation.
    m, C = 1.0, 0.0
    for _ in range(3000):
        noise = load / (1.0 - C) ** 2
        m = math.erf(m / math.sqrt(2.0 * noise))
        C = math.sqrt(2.0 / (math.pi * noise)) * math.exp(-m * m / (2.0 * noise))
    assert np.isclose(rc.ags_overlap(load), m, rtol=1e-6)


def test_ags_overlap_drops_to_zero_and_rejects_bad_loads():
    assert rc.ags_overlap(1.001 * rc.critical_load()) == 0.0
    with pytest.raises(ValueError, match="load"):
        rc.ags_overlap(0.0)


# Dense associative memory (Krotov and Hopfield, 2016)


def test_dense_recall_of_degree_two_is_the_hopfield_network():
    X = rc.random_patterns(9, 40, 0)
    cue = rc.random_patterns(1, 40, 1)[0]
    dense = rc.dense_recall(X, cue, degree=2, sweeps=3, seed=2)
    classic = rc.hopfield_recall(rc.hebbian(X), cue, sweeps=3, seed=2)
    assert np.array_equal(dense.states, classic.states)
    # -sum_mu (xi . s)^2 = 2 N E - P N
    assert np.allclose(dense.energies, 2 * 40 * classic.energies - 9 * 40, rtol=1e-6)


@pytest.mark.parametrize("degree", [2, 3, 4, 5])
def test_dense_recall_never_raises_the_energy(degree):
    X = rc.random_patterns(30, 24, 3)
    r = rc.dense_recall(X, rc.random_patterns(1, 24, 4)[0], degree=degree, sweeps=4)
    assert np.all(np.diff(r.energies) <= 1e-9 * np.abs(r.energies[:-1]))


def test_dense_recall_leaves_a_tied_spin_unchanged():
    X = np.array([[1.0, 1.0], [1.0, -1.0]])
    assert np.array_equal(rc.dense_recall(X, X[0], degree=2).final, X[0])


def test_dense_recall_validation():
    X = rc.random_patterns(2, 4, 0)
    with pytest.raises(ValueError, match="one spin per neuron"):
        rc.dense_recall(X, np.ones(3))
    with pytest.raises(ValueError, match="degree"):
        rc.dense_recall(X, X[0], degree=1)
    with pytest.raises(ValueError, match="patterns"):
        rc.dense_recall(2 * X, X[0])


# Real-time recurrent learning (Williams and Zipser, 1989)


@pytest.mark.parametrize("h0", [None, np.array([0.3, -0.2, 0.1, 0.4, -0.5])])
def test_rtrl_gradient_equals_bptt(h0):
    rng = np.random.default_rng(0)
    p = rc.init_rnn(4, 5, seed=1, scale=1.1)
    x, y = rng.integers(0, 4, 20), rng.integers(0, 4, 20)
    forward, backward = rc.rtrl(p, x, y, h0), rc.bptt(p, x, y, h0)
    assert np.isclose(forward.loss, backward.loss, rtol=1e-6)
    assert np.allclose(forward.hidden, backward.hidden, rtol=1e-6)
    for f in FIELDS:
        a, b = getattr(forward.grads, f), getattr(backward.grads, f)
        assert np.allclose(a, b, rtol=1e-6, atol=1e-12)


def test_train_rtrl_first_step_is_a_clipped_gradient_step():
    p = rc.init_rnn(3, 4, seed=0)
    trained, losses = rc.train_rtrl(p, np.array([0, 1]), lr=0.1, clip=1e6)
    g = rc.bptt(p, np.array([0]), np.array([1]))
    assert losses.shape == (1,) and np.isclose(losses[0], g.loss, rtol=1e-6)
    for f in FIELDS:
        want = getattr(p, f) - 0.1 * getattr(g.grads, f)
        assert np.allclose(getattr(trained, f), want, rtol=1e-6, atol=1e-12)
    clipped, _ = rc.train_rtrl(p, np.array([0, 1]), lr=1.0, clip=0.01)
    moved = sum(np.sum((getattr(clipped, f) - getattr(p, f)) ** 2) for f in FIELDS)
    assert np.isclose(np.sqrt(moved), 0.01, rtol=1e-6)


def test_rtrl_validation():
    p = rc.init_rnn(3, 4)
    with pytest.raises(ValueError, match="same length"):
        rc.rtrl(p, np.array([0, 1]), np.array([1]))
    with pytest.raises(ValueError, match="at least two"):
        rc.train_rtrl(p, np.array([0]))


# Cells: no forget gate, identity weights, bidirectional


def test_no_forget_cell_is_an_lstm_with_its_forget_gate_held_open():
    old, new = rc.NoForgetCell(3, 4, rng=0), nn.LSTMCell(3, 4, np.random.default_rng(1))
    # LSTMCell orders its gates i, f, g, o; a large bias holds f at 1.
    for name in ("weight_x", "weight_h", "bias"):
        i, g, o = np.split(getattr(old, name).data, 3, axis=-1)
        getattr(new, name).data[...] = np.concatenate([i, 0 * i, g, o], axis=-1)
    new.bias.data[4:8] = 50.0
    rng = np.random.default_rng(2)
    a = b = None
    for _ in range(6):
        x = nn.Tensor(rng.normal(size=(2, 3)))
        a, b = old(x, a), new(x, b)
    assert np.allclose(a[0].data, b[0].data, rtol=1e-6)
    assert np.allclose(a[1].data, b[1].data, rtol=1e-6)


def test_identity_cell_passes_gradients_back_unchanged():
    cell = rc.IdentityCell(2, 3, rng=np.random.default_rng(0))
    start = nn.Tensor(np.array([[0.5, 1.0, 2.0]]), requires_grad=True)
    h = start
    for _ in range(200):
        h = cell(nn.Tensor(np.zeros((1, 2))), h)
    (h * nn.Tensor(np.array([[1.0, -2.0, 3.0]]))).sum().backward()
    assert np.allclose(start.grad, [[1.0, -2.0, 3.0]], rtol=1e-6)
    assert cell(nn.Tensor(np.ones((4, 2)))).shape == (4, 3)


@pytest.mark.parametrize(
    "cell",
    [rc.ElmanCell(2, 3), rc.IdentityCell(2, 3), rc.NoForgetCell(2, 3)]
    + [nn.LSTMCell(2, 3, np.random.default_rng(0)), nn.GRUCell(2, 3, np.random.default_rng(0))],
)
def test_cell_net_steps_the_cell_and_records_its_memory(cell):
    net = rc.CellNet(cell, n_out=2, seed=0)
    x = np.random.default_rng(1).normal(size=(4, 5, 2))
    out = net(x)
    state = None
    for t in range(5):
        new = cell(nn.Tensor(x[:, t])) if state is None else cell(nn.Tensor(x[:, t]), state)
        state = new
    h, memory = state if isinstance(state, tuple) else (state, state)
    assert np.allclose(out.data[:, -1], net.readout(h).data, rtol=1e-6)
    assert np.allclose(net.memory[:, -1], memory.data, rtol=1e-6)


def test_cell_net_rejects_inputs_without_a_time_axis():
    with pytest.raises(ValueError, match="inputs must have shape"):
        rc.CellNet(rc.ElmanCell(2, 3), 1)(np.zeros((4, 2)))


@pytest.mark.parametrize("kind", rc.KINDS)
def test_bidirectional_net_sees_both_sides(kind):
    x = np.random.default_rng(0).integers(0, 4, size=(1, 7))
    changed = x.copy()
    changed[0, -1] = (x[0, -1] + 1) % 4
    both = rc.BidirectionalNet(4, 6, kind, n_out=3)
    assert both(x).shape == (1, 7, 3)
    assert not np.allclose(both(x).data[0, 0], both(changed).data[0, 0], rtol=1e-6)
    one = rc.RecurrentNet(4, 6, kind, n_out=3)
    assert np.allclose(one(x).data[0, :-1], one(changed).data[0, :-1], rtol=1e-6)


def test_bidirectional_net_reversed_with_its_cells_swapped_is_the_same_network():
    net = rc.BidirectionalNet(4, 5, "gru", n_out=2)
    x = np.random.default_rng(0).integers(0, 4, size=(2, 6))
    before = net(x).data
    net.forward_cell, net.backward_cell = net.backward_cell, net.forward_cell
    w = net.readout.weight.data
    axis = w.shape.index(10)
    w[...] = np.roll(w, 5, axis=axis)
    assert np.allclose(net(x[:, ::-1]).data[:, ::-1], before, rtol=1e-6)


# Unitary weights


def test_unitary_matrix_keeps_lengths_over_many_steps():
    W = rc.unitary_matrix(16, seed=3)
    assert np.allclose(np.abs(np.linalg.eigvals(W)), 1.0, rtol=1e-6)
    v = np.random.default_rng(0).normal(size=16)
    assert np.isclose(np.linalg.norm(np.linalg.matrix_power(W, 500) @ v), np.linalg.norm(v))
    assert not np.allclose(W, rc.unitary_matrix(16, seed=4))


# Echo state networks


def test_reservoir_forgets_its_start():
    r = rc.echo_state_reservoir(2, 40, radius=0.8, seed=1)
    x = np.random.default_rng(0).normal(size=(200, 2))
    a = rc.reservoir_states(r, x)
    b = rc.reservoir_states(r, x, h0=np.ones(40))
    gap = np.linalg.norm(a - b, axis=1)
    assert gap[0] > 0.1 and gap[-1] < 1e-8


def test_ridge_readout_minimises_the_penalised_error():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(30, 4)), rng.normal(size=(30, 2))
    W = rc.ridge_readout(X, Y, ridge=0.5)
    assert np.allclose(X.T @ (X @ W - Y) + 0.5 * W, 0.0, atol=1e-10)


def test_memory_capacity_stays_below_the_number_of_units():
    capacity = rc.memory_capacity(rc.echo_state_reservoir(1, 20, input_scale=0.1), 50)
    assert capacity.shape == (50,) and np.all((capacity >= 0) & (capacity <= 1))
    assert 5 < capacity.sum() < 20


def test_reservoir_validation():
    r = rc.echo_state_reservoir(1, 20)
    with pytest.raises(ValueError, match="density"):
        rc.echo_state_reservoir(1, 20, density=0.0)
    with pytest.raises(ValueError, match="no cycles"):
        rc.echo_state_reservoir(1, 2, density=1e-9)
    with pytest.raises(ValueError, match="one column"):
        rc.reservoir_states(r, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="h0"):
        rc.reservoir_states(r, np.zeros((3, 1)), h0=np.zeros(4))
    with pytest.raises(ValueError, match="same length"):
        rc.ridge_readout(np.zeros((3, 2)), np.zeros((4, 1)))
    with pytest.raises(ValueError, match="one input"):
        rc.memory_capacity(rc.echo_state_reservoir(2, 20), 5)


# Tasks


def test_latch_stream_asks_for_each_segments_bit():
    x, y = tasks.latch_stream(3, 4, 2, seed=0)
    assert x.shape == y.shape == (3, 16)
    assert np.array_equal(x[:, ::4], y[:, 3::4]) and np.all(x[:, 3::4] == 4)
    assert np.sum(y >= 0) == 12


def test_neighbour_sum_adds_both_neighbours():
    x, y = tasks.neighbour_sum(2, 6, seed=0)
    assert np.array_equal(y[:, 1:-1], x[:, :-2] + x[:, 2:])
    assert np.all(y[:, [0, -1]] == -1)


def test_adding_problem_marks_one_number_in_each_half():
    x, y = tasks.adding_problem(20000, 9, seed=0)
    assert np.all(x[:, :4, 1].sum(1) == 1) and np.all(x[:, 4:, 1].sum(1) == 1)
    assert np.isclose(np.mean((y - 1) ** 2), 1 / 6, rtol=0.03)


def test_mackey_glass_follows_its_equation_and_range():
    x = tasks.mackey_glass(500)
    assert x.shape == (500,) and 0.2 < x.min() < 0.6 and 1.1 < x.max() < 1.5
    # A short delay settles on the fixed point 0.2 x / (1 + x^10) = 0.1 x, x = 1.
    assert np.allclose(tasks.mackey_glass(300, delay=2.0)[-10:], 1.0, rtol=1e-6)
