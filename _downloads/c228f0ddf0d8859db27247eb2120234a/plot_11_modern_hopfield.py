r"""
Hopfield networks is all you need (2020)
========================================

Ramsauer and colleagues replaced the quadratic Hopfield energy by a log-sum-exp over
the stored patterns :math:`X` (one per row),

.. math::

   E(\xi) = -\beta^{-1}\log\sum_\mu e^{\beta x_\mu^\top \xi} + \tfrac12 \xi^\top\xi,
   \qquad \xi \leftarrow X^\top \operatorname{softmax}(\beta X \xi) .

The update is exactly one softmax attention read with the state as the query and the
patterns as keys and values. It never raises the energy, it usually converges in one
step, and it stores exponentially many continuous patterns.

Retrieve from a noisy query, check the update against attention, and beat the classical
capacity.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# One update is one attention read
# --------------------------------

rng = np.random.default_rng(0)
N, P, beta = 32, 64, 1.0
X = rc.key_embeddings(P, N, seed=0) * np.sqrt(N)
xi = X[5] + 0.5 * rng.normal(size=N)
update = rc.modern_update(X, xi, beta)
z = beta * X @ xi
p = np.exp(z - np.max(z))
p /= p.sum()
assert np.allclose(update, X.T @ p)

# %%
# Retrieval in one step, energy downhill
# --------------------------------------

recall = rc.modern_retrieve(X, xi, beta, steps=4)
print("energies:", np.round(recall.energies, 4))
assert np.all(np.diff(recall.energies) <= 1e-12)
assert np.allclose(recall.states[1], X[5], atol=1e-3)
nearest = np.argmax(X @ recall.final)
assert nearest == 5

# %%
# Twice as many patterns as dimensions
# ------------------------------------
# A classical Hopfield network of 32 neurons holds about 4 patterns; here 64 patterns
# in 32 dimensions are each retrieved from a corrupted query.

hits = 0
for mu in range(P):
    query = X[mu] + 0.5 * rng.normal(size=N)
    hits += int(np.argmax(X @ rc.modern_update(X, query, beta)) == mu)
print(f"retrieved {hits} of {P} patterns")
assert hits == P

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_sequence(recall.energies, ax=axes[0], ylabel="energy")
axes[0].set_xlabel("update")
plots.plot_heatmap(
    np.vstack([xi, recall.states[1], X[5]]),
    ax=axes[1],
    title="query, one update, stored pattern",
    xlabel="unit",
    ylabel="",
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Lower :math:`\beta` to 0.01. Show that the update returns nearly the mean of all
# patterns (a "metastable" state) instead of pattern 5.
#
# A worked solution is in :doc:`/exercises/recurrent`.
