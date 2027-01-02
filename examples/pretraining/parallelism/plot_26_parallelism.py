r"""
Data, tensor and pipeline parallelism (GPipe, Megatron-LM, ZeRO, 2018-2019)
===========================================================================

A model too large for one device can be cut in three ways.

- **Data parallelism** copies the model and splits the batch. The averaged
  gradients equal those of the whole batch.
- **Tensor parallelism** (Megatron-LM) splits each weight matrix. An MLP splits
  cleanly because its nonlinearity acts on one hidden unit at a time:

  .. math::

     \phi(x W_1) W_2 = \sum_k \phi(x W_1^{(k)}) W_2^{(k)}.

- **Pipeline parallelism** (GPipe) gives each device some of the layers and
  cuts the batch into :math:`M` micro-batches, so that :math:`S` stages are
  busy a fraction :math:`M / (M + S - 1)` of the time.

ZeRO keeps data parallelism but stops repeating the optimizer state, the
gradients and the weights on every device.

Everything here runs in one process. It checks that the split computation gives
the same numbers and counts memory and idle time; it does not measure speed.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import pretraining as pt
from generativeaikit.pretraining.systems.parallel import (
    data_parallel_gradients,
    pipeline_schedule,
    pipeline_utilization,
    tensor_parallel_mlp,
    zero_memory,
)
from generativeaikit.pretraining.utils import shakespeare_ids, windows

# %%
# Splitting the batch and the matrices changes nothing
# ----------------------------------------------------

tok, ids = shakespeare_ids("train")
rng = np.random.default_rng(0)
model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, 32, seed=0)
batch = pt.causal_lm(windows(ids, 33, 16, rng))
whole = data_parallel_gradients(model, batch, 1)
split = data_parallel_gradients(model, batch, 8)
gap = max(float(np.abs(whole[k] - split[k]).max()) for k in whole)
print(f"largest gradient difference, 1 against 8 workers: {gap:.1e}")
assert all(np.allclose(whole[k], split[k], rtol=1e-6, atol=1e-7) for k in whole)

x, W1, W2 = rng.normal(size=(8, 32)), rng.normal(size=(32, 128)), rng.normal(size=(128, 32))
one = tensor_parallel_mlp(x, W1, W2, 1)
four = tensor_parallel_mlp(x, W1, W2, 4)
assert np.allclose(one.output, four.output, rtol=1e-6)
assert four.weights_per_device * 4 == one.weights_per_device
print(f"weights per device: {one.weights_per_device} -> {four.weights_per_device}")

# %%
# Idle stages and repeated memory
# -------------------------------
# With one micro-batch, four stages take turns and each idles three quarters of
# the time. The memory figures are ZeRO's own example, 7.5 billion parameters
# on 64 devices.

S = 4
micro = np.arange(1, 33)
busy = [pipeline_utilization(S, int(m)) for m in micro]
assert np.isclose(busy[0], 1 / S, rtol=1e-6)
assert np.isclose(busy[7], 8 / 11, rtol=1e-6)

memory = [zero_memory(7.5e9, 64, stage) / 1e9 for stage in range(4)]
print("GB per device, ZeRO stages 0 to 3:", np.round(memory, 1))
assert np.allclose(memory, [120.0, 31.40625, 16.640625, 1.875], rtol=1e-6)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
table = pipeline_schedule(S, 8)
axes[0].imshow(np.where(table < 0, np.nan, table).T, cmap="viridis", aspect="auto")
for (t, s), m in np.ndenumerate(table):
    if m >= 0:
        axes[0].text(t, s, str(m), ha="center", va="center", color="w" if m < 5 else "k")
axes[0].set(xlabel="clock tick", ylabel="stage", yticks=range(S), title="Micro-batch in each stage")
axes[1].plot(micro, busy)
axes[1].plot(8, busy[7], "o", color="C3")
axes[1].set(
    xlabel="micro-batches", ylabel="fraction of time busy", ylim=(0, 1), title=f"{S} stages"
)
axes[2].bar(["data\nparallel", "ZeRO-1", "ZeRO-2", "ZeRO-3"], memory)
for i, gb in enumerate(memory):
    axes[2].text(i, gb + 2, f"{gb:.1f}", ha="center")
axes[2].set(ylabel="GB per device", ylim=(0, 132), title="7.5B parameters, 64 devices")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A pipeline has 8 stages. How many micro-batches keep it busy at least 90% of
# the time? If the batch has 32 rows, what limits that choice?
#
# A worked solution is in :doc:`/exercises/pretraining`.
