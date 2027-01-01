r"""
Pointer networks (Vinyals, Fortunato and Jaitly, 2015)
======================================================

A decoder with a fixed output vocabulary cannot sort a list: the answer is a sequence of
*positions in the input*, and their number changes with the input. Pointer networks drop
the output layer and use the additive attention weights themselves as the prediction,

.. math::

   u^i_j = v^\top \tanh(W_1 e_j + W_2 d_i), \qquad
   p(C_i = j \mid C_1, \ldots, C_{i-1}) = \operatorname{softmax}(u^i)_j ,

with :math:`e_j` the encoder states and :math:`d_i` the decoder state. The same weights
serve every input length. The paper solves convex hulls and small travelling-salesman
tours this way.

Here a network with 32 hidden units learns to sort 4 to 8 random numbers, then sorts 20.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import PointerNetwork
from generativeaikit.attention.visualizers import plot_bars

# %%
# Learning to sort
# ----------------
# The target is ``argsort``: point at the smallest number, then at the next one.
net = PointerNetwork(1, 32, rng=0)


def batches(rng):
    while True:
        x = rng.random((64, rng.integers(4, 9), 1))
        yield x, np.argsort(x[:, :, 0], axis=1)


nn.train(
    net,
    batches(np.random.default_rng(0)),
    lambda m, b: m.loss(*b),
    nn.Adam(net.parameters(), lr=5e-3),
    steps=600,
    seed=0,
    log_every=10**9,
)

# %%
# Lengths it never saw
# --------------------
# Accuracy counts the output steps that point at the right element. A softmax over a fixed
# set of eight positions could not even express the answer for 12 or 20 numbers.
rng = np.random.default_rng(1)
accuracy = {}
for length in (6, 8, 12, 20):
    x = rng.random((300, length, 1))
    accuracy[length] = float((net.decode(x) == np.argsort(x[:, :, 0], axis=1)).mean())
print("pointers right:", {n: round(a, 3) for n, a in accuracy.items()})
assert accuracy[8] > 0.95
assert accuracy[20] > 0.9

# %%
# The attention weights are the output
# ------------------------------------
# One list of 12 numbers. Columns are in input order, rows are output steps, and each row
# puts its weight on the next number in sorted order (crosses).
x = np.random.default_rng(3).random((1, 12, 1))
order = np.argsort(x[:, :, 0], axis=1)
with nn.no_grad():
    weights = net(x, order).data[0]
print("weight on the correct pointer:", np.round(weights[np.arange(12), order[0]], 2))
assert np.allclose(weights.sum(-1), 1.0)
assert weights[np.arange(12), order[0]].mean() > 0.8

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=(1.3, 1))
image = axes[0].imshow(weights, cmap="Blues", vmin=0, vmax=1)
axes[0].plot(order[0], np.arange(12), "x", color="tab:red", ms=6, label="correct pointer")
axes[0].set_xticks(range(12), [f"{v:.2f}" for v in x[0, :, 0]], rotation=60)
axes[0].set_xlabel("input number")
axes[0].set_ylabel("output step")
axes[0].set_title("pointer distribution")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
fig.colorbar(image, ax=axes[0], label="probability")
plot_bars(
    {f"{n} numbers": a for n, a in accuracy.items()},
    axes[1],
    ylabel="pointers right",
    title="trained on 4 to 8 numbers",
)
axes[1].set_ylim(0, 1.05)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# How many parameters does the network gain when the lists grow from 8 to 80 numbers? See
# :doc:`/exercises/attention`.
