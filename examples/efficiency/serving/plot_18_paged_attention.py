r"""
PagedAttention (2023)
=====================

A server batches many requests whose KV caches grow one token per step, and it
cannot know the output lengths in advance. Reserving the maximum length for
each request leaves most of the memory empty (internal fragmentation). Kwon et
al. borrowed virtual memory from operating systems: the KV cache lives in
fixed-size *blocks* that are allocated on demand and located through a per-sequence
block table, so a sequence wastes less than one block:

.. math::

   \text{waste}_\text{contiguous} = 1 - \frac{\ell}{L_\text{max}}, \qquad
   \text{waste}_\text{paged} = 1 - \frac{\ell}{B\,\lceil \ell / B \rceil} < \frac{B}{\ell} .

The memory freed goes into a larger batch, which is throughput. The attention
kernel gathers keys through the block table, and gives exactly the result of
contiguous attention. This example simulates the scheduler on a synthetic
request trace; nothing is served.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

# Two arrivals per step: more than the pool can hold, so memory sets the batch.
trace = ef.request_trace(200, seed=0, rate=2.0, prompt=(8, 64), output=(8, 128))
capacity = 4096
runs = {
    "contiguous": ef.simulate_serving(trace, capacity, policy="contiguous"),
    "paged (B=16)": ef.simulate_serving(trace, capacity, policy="paged", block_size=16),
}
for name, r in runs.items():
    print(
        f"{name:13s} waste {r.waste:.2f}, mean batch {r.throughput:.1f}, "
        f"finished by step {r.finished.max()}, preemptions {r.preemptions}"
    )
contig, paged = runs["contiguous"], runs["paged (B=16)"]
assert paged.waste < 0.2 < 0.5 < contig.waste
assert paged.throughput > 1.5 * contig.throughput
assert paged.finished.max() < contig.finished.max()

# %%
# The paged scheduler admits optimistically, so it also pays: when the pool runs
# dry it preempts the newest request, which restarts from its prompt later (the
# 216 preemptions above). It still finishes the trace in about half the steps.
#
# Block size
# ----------
# Smaller blocks waste less, but every block costs a table entry and a gather.

sizes = [4, 8, 16, 32, 64]
sweep = [ef.simulate_serving(trace, capacity, policy="paged", block_size=b) for b in sizes]
waste = [r.waste for r in sweep]
for b, r in zip(sizes, sweep, strict=True):
    print(f"B={b:2d}: waste {r.waste:.3f}, mean batch {r.throughput:.1f}")
assert all(a < b for a, b in zip(waste[:-1], waste[1:], strict=True))

# %%
# An independent check
# --------------------
# Interleave five sequences of random lengths in one pool, writing each token's
# key and value where :class:`~generativeaikit.efficiency.BlockAllocator` says, and fork
# one sequence (parallel sampling shares its prompt blocks, copy-on-write).
# Attention through the block tables equals attention over the contiguous keys,
# and the fork costs no new block until the child writes.

rng = np.random.default_rng(1)
d, B = 8, 4
pool = ef.BlockAllocator(64, block_size=B)
k_pool, v_pool = np.zeros((2, 64, B, d))
keys: dict[int, list[np.ndarray]] = {s: [] for s in range(5)}
values: dict[int, list[np.ndarray]] = {s: [] for s in range(5)}
schedule = rng.integers(0, 5, size=90)
for s in schedule:
    kk, vv = rng.normal(size=(2, d))
    block, offset, copied = pool.append(int(s))
    if copied is not None:
        k_pool[block], v_pool[block] = k_pool[copied], v_pool[copied]
    k_pool[block, offset], v_pool[block, offset] = kk, vv
    keys[int(s)].append(kk)
    values[int(s)].append(vv)
free = pool.num_free
pool.fork(0, 5)
keys[5], values[5] = list(keys[0]), list(values[0])
assert pool.num_free == free  # sharing, not copying
for _ in range(3):
    kk, vv = rng.normal(size=(2, d))
    block, offset, copied = pool.append(5)
    if copied is not None:
        k_pool[block], v_pool[block] = k_pool[copied], v_pool[copied]
    k_pool[block, offset], v_pool[block, offset] = kk, vv
    keys[5].append(kk)
    values[5].append(vv)
for s, ks in keys.items():
    K, V, q = np.array(ks), np.array(values[s]), rng.normal(size=d)
    p = np.exp(K @ q / np.sqrt(d) - np.max(K @ q / np.sqrt(d)))
    want = p @ V / p.sum()
    got = ef.paged_attention(q, k_pool, v_pool, pool.tables[s], len(ks))
    assert np.allclose(got, want, atol=1e-12)
    assert len(pool.tables[s]) == -(-len(ks) // B)  # ceil(length / B) blocks
print("paged attention equals contiguous attention for all 6 sequences")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves({k: v.running for k, v in runs.items()}, smooth=1, ax=ax1)
ax1.set_ylabel("requests in the batch")
ax1.set_title(f"Batch size over time, {capacity} KV slots")
plots.plot_sweep(
    sizes,
    {"paged": waste},
    baseline=contig.waste,
    xlabel="block size B",
    ylabel="wasted KV slots",
    ax=ax2,
)
ax2.set_xscale("log", base=2)
ax2.set_title("Fragmentation against block size (dashed: contiguous)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Halve the capacity to 2048 slots. How many preemptions does the paged scheduler
# need, and does it still beat contiguous allocation on throughput?
#
# A worked solution is in :doc:`/exercises/efficiency`.
