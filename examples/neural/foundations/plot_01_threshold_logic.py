r"""
McCulloch-Pitts threshold logic (1943)
======================================

A McCulloch-Pitts unit fires when the weighted sum of its binary inputs reaches a
threshold:

.. math::

    y = \mathbf{1}\Big[\sum_i w_i x_i \ge \theta\Big].

With the right weights and thresholds single units compute AND, OR, NOT, NAND and NOR,
and wiring units together computes any Boolean function. XOR, for example, is
``AND(OR(a, b), NAND(a, b))``.
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.neural.systems.history import GATES, gate, xor_network

# %%
# Truth tables
# ------------
# Each two-input gate is a single unit. We evaluate every gate on all four input
# patterns and check it against Python's bitwise operators.

bits = np.array(list(itertools.product([0, 1], repeat=2)))
a, b = bits[:, 0], bits[:, 1]
expected = {"AND": a & b, "OR": a | b, "NAND": 1 - (a & b), "NOR": 1 - (a | b)}
for name, truth in expected.items():
    assert np.array_equal(gate(name, bits), truth)
assert np.array_equal(gate("NOT", np.array([[0], [1]])), [1, 0])
assert np.array_equal(xor_network(bits), a ^ b)
for name, (w, theta) in GATES.items():
    print(f"{name:5s} weights={w} threshold={theta}")

# %%
# The gates and the two-layer XOR network
# ---------------------------------------

names = ["AND", "OR", "NAND", "NOR", "XOR (2 layers)"]
tables = [gate(n, bits) for n in names[:4]] + [xor_network(bits)]
fig, axes = plt.subplots(1, 5, figsize=(11, 2.6))
for ax, name, out in zip(axes, names, tables, strict=True):
    ax.imshow(out.reshape(2, 2), cmap="Greys", vmin=-0.3, vmax=1.3)
    for (i, j), v in np.ndenumerate(out.reshape(2, 2)):
        ax.text(j, i, str(v), ha="center", va="center", color="tab:red", fontsize=14)
    ax.set(title=name, xticks=[0, 1], yticks=[0, 1], xlabel="b", ylabel="a")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Build a three-input majority gate from one unit. See :doc:`/exercises/neural`.
