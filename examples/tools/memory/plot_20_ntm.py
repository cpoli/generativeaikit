r"""
Neural Turing machines: a memory to write to (2014)
===================================================

Graves, Wayne and Danihelka gave a network a matrix of memory :math:`M` with a read head and
a write head. Each head spreads a weight :math:`w` over the slots, by content or by shifting
its last position, so reading and writing are differentiable,

.. math::

   r = \sum_i w_i M_i, \qquad M_i \leftarrow M_i (1 - w_i e) + w_i a ,

and gradient descent can discover an algorithm. The test is copying a sequence that is
longer than any seen in training.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Copying longer sequences
# ------------------------
# Both models train on sequences of 1 to 6 random 4-bit vectors for the same number of steps.
# The LSTM has nine times as many parameters. It keeps the sequence in a fixed state vector
# and degrades with length; the Turing machine goes on to more than twice the training length.
# It has 16 slots, so it cannot go on for ever.

ntm = tl.NeuralTuringMachine(seed=1)
lstm = tl.LSTMCopier(seed=1)
lengths = (3, 6, 8, 10, 14)
accuracy = {}
for name, model in (("NTM", ntm), ("LSTM", lstm)):
    tl.train_copy(model)
    accuracy[name] = [tl.copy_accuracy(model, n) for n in lengths]
    print(name, model.num_parameters(), "parameters:", np.round(accuracy[name], 2))
assert min(accuracy["NTM"]) > 0.98
assert accuracy["LSTM"][-1] < 0.7

# %%
# What it learned
# ---------------
# While the sequence comes in, the write head moves one slot per step. From the stop flag on,
# the read head goes through the same slots in the same order. It reads one step ahead: the
# controller uses at each step what the head read at the step before.

n = 10
x, _ = tl.copy_sequences(1, n, seed=3)
trace = ntm.trace(x)
written = trace.write[0, 1 : n + 1].argmax(-1)
read = trace.read[0, -n - 1 : -1].argmax(-1)
print("written slots:", written.tolist())
print("read slots:   ", read.tolist())
assert len(set(written.tolist())) == n and np.array_equal(written, read)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for name, a in accuracy.items():
    axes[0].plot(lengths, a, "o-", label=name)
axes[0].axvspan(1, 6, color="0.9", label="training lengths")
axes[0].axhline(0.5, color="0.5", ls="--", lw=1)
axes[0].set_xlabel("sequence length")
axes[0].set_ylabel("fraction of bits right")
axes[0].legend(loc="lower left")
for ax, w, title in ((axes[1], trace.write[0], "write"), (axes[2], trace.read[0], "read")):
    plots.plot_heatmap(w.T, ax=ax)
    ax.set_xlabel("time step")
    ax.set_ylabel("memory slot")
    ax.set_title(f"{title} weights")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A head that shifts by one slot leaks: it puts 0.9 of its weight on the right slot and 0.05
# on each neighbour. How much of its weight is on the right slot after 10 shifts? What does
# sharpening, :math:`w_i \to w_i^\gamma / \sum_j w_j^\gamma`, with :math:`\gamma = 3` after
# every shift do?
#
# A worked solution is in :doc:`/exercises/tools`.
