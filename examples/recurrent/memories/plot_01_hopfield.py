r"""
Hopfield's associative memory (1982)
====================================

John Hopfield stored :math:`P` patterns :math:`\xi^\mu \in \{\pm 1\}^N` in the
symmetric weights of a network of binary neurons by the Hebb rule,

.. math::

   W = \frac1N \sum_\mu \xi^\mu \xi^{\mu\top}, \qquad W_{ii} = 0,

and recalled them by updating one neuron at a time,
:math:`s_i \leftarrow \operatorname{sgn}(W_i s)`. Each update can only lower the
energy :math:`E = -\tfrac12 s^\top W s`, so a corrupted cue rolls downhill into the
nearest stored pattern. Recall breaks down near :math:`P \approx 0.14 N`.

Store patterns, recall one from a noisy cue, then measure the capacity.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Recall from a corrupted cue
# ---------------------------
# Store 10 patterns in 200 neurons and flip a quarter of the first pattern's bits.

N, P = 200, 10
patterns = rc.random_patterns(P, N, seed=0)
net = rc.hebbian(patterns)
rng = np.random.default_rng(1)
cue = patterns[0].copy()
flip = rng.choice(N, N // 4, replace=False)
cue[flip] *= -1
recall = rc.hopfield_recall(net, cue, sweeps=4, seed=0)
print("overlap of cue:", cue @ patterns[0] / N, " after recall:", recall.final @ patterns[0] / N)
assert np.array_equal(recall.final, patterns[0])

# %%
# The energy only goes down
# -------------------------
# Recompute :math:`-\tfrac12 s^\top W s` from the Hebb weights built by hand.

W = patterns.T @ patterns / N
np.fill_diagonal(W, 0.0)
assert np.allclose(W, net.weights)
energies = np.array([-0.5 * s @ W @ s for s in recall.states])
assert np.allclose(energies, recall.energies)
assert np.all(np.diff(energies) <= 1e-12)
print("energy by sweep:", np.round(energies, 2))

# %%
# Capacity
# --------
# The mean overlap with the stored pattern stays near 1 at low load and falls
# once the load passes about 0.14.

loads = np.array([0.02, 0.05, 0.08, 0.11, 0.14, 0.18, 0.24, 0.3])
curve = rc.capacity_curve(100, loads, seed=0)
print(dict(zip(loads.tolist(), np.round(curve.success, 3).tolist(), strict=True)))
assert curve.success[0] > 0.99 and curve.success[-1] < 0.8

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_capacity(curve, ax=ax)
ax.set_title("Hopfield recall collapses near P/N = 0.14")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Hopfield found that correlated patterns are stored far worse than random ones.
# Store 10 patterns that all share their first 100 bits and measure the recall
# overlap from the same corrupted cue.
#
# A worked solution is in :doc:`/exercises/recurrent`.
