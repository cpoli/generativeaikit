"""Tests for request traces, the paged block allocator, serving simulation and H2O."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.core.base import Requests


def test_request_trace_ranges_and_validation() -> None:
    t = ef.request_trace(200, seed=1, rate=2.0, prompt=(3, 5), output=(1, 1))
    assert t.n == 200 and t.arrival[0] == 0
    assert np.all(np.diff(t.arrival) >= 0)
    assert t.prompt.min() >= 3 and t.prompt.max() <= 5 and np.all(t.output == 1)
    for bad in [{"prompt": (0, 3)}, {"output": (5, 2)}]:
        with pytest.raises(ValueError):
            ef.request_trace(3, **bad)  # type: ignore[arg-type]


def test_allocator_fork_copy_on_write_and_free() -> None:
    pool = ef.BlockAllocator(3, block_size=2)
    pool.append(0), pool.append(0)
    pool.fork(0, 1)
    assert pool.ref[0] == 2
    # Block 0 is full, so the child's next token opens a fresh block: no copy.
    assert pool.append(1) == (1, 0, None)
    pool.fork(1, 2)
    assert not pool.can_append(0) or pool.num_free == 1
    block, offset, copied = pool.append(2)  # shared, partly filled: copy-on-write
    assert (offset, copied) == (1, 1) and block == 2 and pool.ref[1] == 1
    assert pool.num_free == 0 and not pool.can_append(0)
    assert pool.can_append(1)  # its last block is now private and has room
    with pytest.raises(MemoryError):
        pool.append(0)
    with pytest.raises(ValueError):
        pool.fork(0, 1)
    pool.free(2)
    assert pool.num_free == 1 and pool.ref[0] == 2
    pool.free(1), pool.free(0)
    assert pool.num_free == 3 and not pool.ref.any()


@settings(max_examples=25, deadline=None)
@given(st.integers(1, 40), st.integers(1, 5), st.integers(0, 2**16))
def test_paged_attention_equals_dense(length: int, block: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_blocks = -(-length // block)
    table = rng.permutation(n_blocks + 3)[:n_blocks].tolist()
    k, v, q = rng.normal(size=(length, 4)), rng.normal(size=(length, 4)), rng.normal(size=4)
    k_pool, v_pool = np.zeros((n_blocks + 3, block, 4)), np.zeros((n_blocks + 3, block, 4))
    for t in range(length):
        k_pool[table[t // block], t % block] = k[t]
        v_pool[table[t // block], t % block] = v[t]
    s = k @ q / 2.0
    p = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
    assert np.allclose(ef.paged_attention(q, k_pool, v_pool, table, length), p @ v)


def test_paged_attention_rejects_short_table() -> None:
    with pytest.raises(ValueError):
        ef.paged_attention(np.zeros(2), np.zeros((3, 2, 2)), np.zeros((3, 2, 2)), [0], 3)


def test_paged_serving_wastes_less_than_one_block_per_request() -> None:
    t = ef.request_trace(60, seed=2, rate=1.0)
    paged = ef.simulate_serving(t, 4096, "paged", block_size=16)
    flat = ef.simulate_serving(t, 4096, "contiguous")
    assert np.all(paged.finished >= 0) and np.all(flat.finished >= 0)
    # Internal fragmentation only: at most block_size - 1 empty slots per running request.
    assert np.all(paged.reserved - paged.used <= 15 * paged.running + 16)
    assert np.all(paged.reserved <= 4096) and np.all(flat.reserved <= 4096)
    assert paged.waste < 0.2 < flat.waste
    assert paged.throughput > flat.throughput
    assert paged.finished.max() < flat.finished.max()


def test_tight_pool_preempts_and_still_finishes() -> None:
    t = ef.request_trace(30, seed=3, rate=5.0)
    longest = int((t.prompt + t.output).max())
    res = ef.simulate_serving(t, 2 * longest, "paged", block_size=4)
    assert res.preemptions > 0 and np.all(res.finished >= 0)
    # The generated-token count is exact: one token per running request per step.
    assert res.running.sum() >= t.output.sum()


def test_lone_request_preempts_itself_never() -> None:
    t = Requests(arrival=np.array([0, 0]), prompt=np.array([3, 3]), output=np.array([5, 5]))
    res = ef.simulate_serving(t, 8, "paged", block_size=4)
    assert np.all(res.finished >= 0) and res.preemptions >= 1


def test_simulate_serving_validation_and_idle_waste() -> None:
    t = Requests(arrival=np.array([0, 50]), prompt=np.array([2, 2]), output=np.array([1, 1]))
    res = ef.simulate_serving(t, 16, "contiguous", max_len=8)
    assert res.finished.tolist() == [0, 50] and 0 < res.waste < 1
    empty = ef.core.base.ServingResult(
        running=np.zeros(2),
        used=np.zeros(2),
        reserved=np.zeros(2),
        finished=np.zeros(0),
        preemptions=0,
        capacity=1,
    )
    assert empty.waste == 0.0
    with pytest.raises(ValueError):
        ef.simulate_serving(t, 16, "lazy")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ef.simulate_serving(t, 16, "contiguous", max_len=2)
    with pytest.raises(ValueError):
        ef.simulate_serving(t, 2, "contiguous")
    with pytest.raises(ValueError):
        ef.simulate_serving(t, 2, "paged", block_size=1)


def heads(seed: int = 0, T: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, k, v = rng.normal(size=(3, T, 8))
    k[0] = 6 * q.mean(axis=0) / np.linalg.norm(q.mean(axis=0)) ** 2  # attention sink
    return q, k, v


def test_full_budget_is_exact_and_caches_are_bounded() -> None:
    q, k, v = heads()
    full = ef.evict_attention(q, k, v, 40)
    assert full.error < 1e-12 and np.allclose(full.out, ef.naive_attention(q, k, v, True).out)
    for policy in ["h2o", "recent", "random"]:
        r = ef.evict_attention(q, k, v, 6, policy, seed=1)  # type: ignore[arg-type]
        assert r.kept.sum(axis=1).max() == 6
        assert not np.triu(r.kept, 1).any()  # causal
        assert np.all(r.kept[np.arange(40), np.arange(40)])  # current key always kept


def test_recent_keeps_a_sliding_window_and_h2o_keeps_the_sink() -> None:
    q, k, v = heads(1)
    recent = ef.evict_attention(q, k, v, 5, "recent")
    assert recent.kept[20].nonzero()[0].tolist() == [16, 17, 18, 19, 20]
    h2o = ef.evict_attention(q, k, v, 5, "h2o")
    assert h2o.kept[:, 0].all()
    assert h2o.error < recent.error
    rand = ef.evict_attention(q, k, v, 5, "random", seed=0)
    assert h2o.error < rand.error
    same = ef.evict_attention(q, k, v, 5, "h2o", recent=5)
    assert np.array_equal(same.kept, recent.kept)


def test_evict_attention_validation() -> None:
    q, k, v = heads()
    with pytest.raises(ValueError):
        ef.evict_attention(q, k, v, 4, "lru")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ef.evict_attention(q, k, v, 4, recent=5)


def test_static_batching_waits_for_the_longest_request() -> None:
    trace = Requests(np.zeros(4, dtype=int), np.full(4, 2), np.array([3, 8, 5, 1]))
    r = ef.simulate_serving(trace, 20, "contiguous", batching="static")
    # Two requests of at most 10 slots fit: the batches take 8 and 5 steps.
    assert len(r.running) == 13
    assert r.running.sum() == trace.output.sum()
    c = ef.simulate_serving(trace, 20, "contiguous", batching="continuous")
    assert len(c.running) < 13 and np.all(c.finished <= r.finished)
    with pytest.raises(ValueError):
        ef.simulate_serving(trace, 20, "paged", batching="static")
    with pytest.raises(ValueError):
        ef.simulate_serving(trace, 20, "contiguous", batching="other")
