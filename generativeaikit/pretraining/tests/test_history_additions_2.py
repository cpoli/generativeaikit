"""Tests of parallelism, permutation LMs, model collapse, EWC and weight averaging."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.systems import (
    averaging,
    collapse,
    forgetting,
    parallel,
    permutation,
)


def tiny(seed=0):
    return pt.TinyTransformer(7, 8, 1, 2, 6, seed=seed)


def tokens(shape, seed=0):
    return np.random.default_rng(seed).integers(0, 7, shape)


# --- parallelism -----------------------------------------------------------


def test_data_parallel_gradients_equal_those_of_the_whole_batch():
    model, batch = tiny(), pt.causal_lm(tokens((6, 7)))
    pt.objective_loss(model, batch).backward()
    direct = {name: p.grad.copy() for name, p in model.named_parameters()}
    for workers in (1, 2, 3, 6):
        split = parallel.data_parallel_gradients(model, batch, workers)
        for name, g in direct.items():
            np.testing.assert_allclose(split[name], g, rtol=1e-6, atol=1e-10)


def test_data_parallel_rejects_uneven_shards():
    batch = pt.causal_lm(tokens((6, 7)))
    with pytest.raises(ValueError, match="do not divide"):
        parallel.data_parallel_gradients(tiny(), batch, 4)
    batch.targets[0, 0] = -1
    with pytest.raises(ValueError, match="weighted average"):
        parallel.data_parallel_gradients(tiny(), batch, 2)


@pytest.mark.parametrize("devices", [1, 3, 10])
def test_tensor_parallel_mlp_matches_one_device(devices):
    rng = np.random.default_rng(0)
    x, W1, W2 = rng.normal(size=(4, 5)), rng.normal(size=(5, 10)), rng.normal(size=(10, 3))
    r = parallel.tensor_parallel_mlp(x, W1, W2, devices)
    np.testing.assert_allclose(r.output, np.maximum(x @ W1, 0) @ W2, rtol=1e-6)
    assert r.partial.shape == (devices, 4, 3)
    assert r.weights_per_device == -(-10 // devices) * 8
    assert r.reduced_values == 12


def test_tensor_parallel_mlp_needs_a_unit_per_device():
    with pytest.raises(ValueError, match="exceed"):
        parallel.tensor_parallel_mlp(np.ones((1, 2)), np.ones((2, 2)), np.ones((2, 1)), 3)


def test_pipeline_runs_every_micro_batch_through_every_stage_in_order():
    table = parallel.pipeline_schedule(3, 5)
    assert table.shape == (7, 3)
    for stage in range(3):
        ticks = np.flatnonzero(table[:, stage] >= 0)
        np.testing.assert_array_equal(table[ticks, stage], np.arange(5))
        np.testing.assert_array_equal(ticks, np.arange(5) + stage)
    assert np.isclose(parallel.pipeline_utilization(3, 5), 5 / 7, rtol=1e-6)


def test_zero_memory_stages():
    got = [parallel.zero_memory(1.0, 4, stage) for stage in range(4)]
    np.testing.assert_allclose(got, [16, 7, 5.5, 4], rtol=1e-6)
    np.testing.assert_allclose([parallel.zero_memory(1.0, 1, s) for s in range(4)], 16, rtol=1e-6)
    with pytest.raises(ValueError, match="stage"):
        parallel.zero_memory(1.0, 4, 4)


# --- permutation language model --------------------------------------------


def test_permutation_lm_depends_only_on_earlier_tokens_in_the_order():
    model = permutation.PermutationLM(7, 8, 2, 2, 6, seed=0)
    ids, order = tokens((1, 6)), np.array([3, 0, 5, 2, 4, 1])
    rank = np.argsort(order)
    base = model(ids, order).data
    for t in range(6):
        other = ids.copy()
        other[0, t] = (other[0, t] + 1) % 7
        moved = np.abs(model(other, order).data - base).max(axis=(0, 2)) > 0
        np.testing.assert_array_equal(moved, rank > rank[t])


def test_blocked_pairs_are_hidden_from_both_streams():
    model = permutation.PermutationLM(7, 8, 2, 2, 6, seed=0)
    ids, order = tokens((1, 6)), np.arange(6)
    blocked = np.zeros((6, 6), dtype=bool)
    blocked[:, 2] = True  # nobody sees token 2
    other = ids.copy()
    other[0, 2] = (other[0, 2] + 1) % 7
    np.testing.assert_array_equal(
        model(ids, order, blocked).data, model(other, order, blocked).data
    )


def test_permutation_loss_trains_and_reaches_every_parameter():
    model = permutation.PermutationLM(7, 8, 1, 2, 6, seed=0)
    ids, rng = np.tile(np.arange(6), (4, 1)), np.random.default_rng(0)
    opt = nn.Adam(model.parameters(), lr=1e-2)
    first = permutation.permutation_loss(model, ids, np.arange(6)).item()
    for _ in range(250):
        opt.zero_grad()
        permutation.permutation_loss(model, ids, rng.permutation(6)).backward()
        opt.step()
    assert all(p.grad is not None for p in model.parameters())
    assert permutation.permutation_loss(model, ids, np.arange(6)).item() < 0.3 * first


def test_permutation_lm_rejects_bad_orders_and_lengths():
    model = permutation.PermutationLM(7, 8, 1, 2, 4, seed=0)
    with pytest.raises(ValueError, match="context"):
        model(tokens((1, 5)), np.arange(5))
    with pytest.raises(ValueError, match="order has 3"):
        model(tokens((1, 4)), np.arange(3))
    with pytest.raises(ValueError, match="permutation"):
        permutation.permutation_masks(np.array([0, 0, 1]))


# --- model collapse --------------------------------------------------------


def test_gaussian_collapse_follows_the_compounded_bias():
    v = collapse.gaussian_collapse(20, 10, runs=20_000, seed=0)
    assert v.shape == (20_000, 11)
    np.testing.assert_allclose(v.mean(axis=0), 0.95 ** np.arange(1, 12), rtol=0.02)
    kept = collapse.gaussian_collapse(20, 10, runs=5000, policy="accumulate", seed=0)
    assert kept.mean(axis=0)[-1] > 0.85 > v.mean(axis=0)[-1]


def test_ngram_collapse_loses_pairs_only_when_data_is_replaced():
    ids = tokens(400)
    lost = collapse.ngram_collapse(ids, ids, 7, 30, seed=0)
    kept = collapse.ngram_collapse(ids, ids, 7, 30, policy="accumulate", seed=0)
    assert lost.distinct[-1] < lost.distinct[0]
    assert kept.distinct[-1] == kept.distinct[0]
    assert lost.loss[-1] > kept.loss[-1]
    assert np.isclose(lost.loss[0], kept.loss[0], rtol=1e-6)


def test_ngram_collapse_restarts_after_a_dead_end():
    ids = np.array([0, 1, 0, 1, 2])  # nothing ever follows token 2
    run = collapse.ngram_collapse(ids, ids, 3, 5, seed=0)
    assert np.all(np.isfinite(run.loss)) and np.all(run.distinct > 0)


def test_collapse_rejects_bad_arguments():
    with pytest.raises(ValueError, match="policy"):
        collapse.gaussian_collapse(5, 2, policy="forget")
    with pytest.raises(ValueError, match="heldout needs"):
        collapse.ngram_collapse(tokens(10), np.array([1]), 7, 2)


# --- elastic weight consolidation ------------------------------------------


def test_fisher_diagonal_is_the_mean_squared_gradient_per_window():
    model, ids = tiny(), tokens((3, 5))
    fisher = forgetting.fisher_diagonal(model, ids)
    want = np.zeros_like(fisher["tok.weight"])
    for row in ids:
        model.zero_grad()
        pt.objective_loss(model, pt.causal_lm(row[None])).backward()
        want += (4 * model.tok.weight.grad) ** 2 / 3
    np.testing.assert_allclose(fisher["tok.weight"], want, rtol=1e-6, atol=1e-12)


def test_ewc_penalty_value_and_gradient():
    layer = nn.Linear(3, 2, bias=False, rng=0)
    fisher = {"weight": np.arange(6.0).reshape(layer.weight.shape)}
    penalty = forgetting.ewc_penalty(layer, {"weight": layer.weight.data - 0.5}, fisher, 4.0)
    penalty.backward()
    assert np.isclose(penalty.item(), 2 * 15 * 0.25, rtol=1e-6)
    np.testing.assert_allclose(layer.weight.grad, 4 * fisher["weight"] * 0.5, rtol=1e-6)
    with pytest.raises(ValueError, match="'weight'"):
        forgetting.ewc_penalty(layer, {}, fisher, 1.0)


# --- weight averaging ------------------------------------------------------


@pytest.mark.parametrize(("decay", "want"), [(None, 3.0), (0.5, 3.75), (0.0, 6.0), (1.0, 1.0)])
def test_weight_average(decay, want):
    layer, average = nn.Linear(1, 1, bias=False), averaging.WeightAverage(decay)
    for w in (1.0, 2.0, 6.0):
        layer.weight.data[:] = w
        average.update(layer)
    assert average.count == 3
    np.testing.assert_allclose(average.state["weight"], want, rtol=1e-6)
    assert layer.weight.data[0, 0] == 6.0


def test_greedy_soup_skips_an_ingredient_that_hurts():
    states = [{"w": np.array([v])} for v in (9.0, 1.5, -1.0)]
    soup, used = averaging.greedy_soup(states, lambda s: -abs(float(s["w"][0])))
    assert used == [2, 1]
    np.testing.assert_allclose(soup["w"], 0.25, rtol=1e-6)


def test_soups_reject_empty_or_mismatched_states():
    with pytest.raises(ValueError, match="at least one"):
        averaging.average_states([])
    with pytest.raises(ValueError, match="at least one"):
        averaging.greedy_soup([], lambda s: 0.0)
    with pytest.raises(ValueError, match="different parameter names"):
        averaging.average_states([{"a": np.ones(1)}, {"b": np.ones(1)}])


def test_parameters_that_the_loss_does_not_use_get_zeros():
    model, ids = tiny(), tokens((2, 5))
    model.spare = nn.Tensor(np.ones(3), requires_grad=True)
    grads = parallel.data_parallel_gradients(model, pt.causal_lm(ids), 2)
    np.testing.assert_array_equal(grads["spare"], 0)
    np.testing.assert_array_equal(forgetting.fisher_diagonal(model, ids)["spare"], 0)
