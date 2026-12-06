r"""
Retentive networks: one layer, three forms (2023)
=================================================

Sun and colleagues gave linear attention an exponential decay :math:`\gamma` and wrote
it three ways that give identical outputs:

.. math::

   \text{parallel: } O = (QK^\top \odot D)V,\; D_{nm} = \gamma^{n-m}[n \ge m];
   \qquad \text{recurrent: } S_n = \gamma S_{n-1} + k_n^\top v_n,\; o_n = q_n S_n,

and a chunkwise form that runs the parallel form inside each chunk and passes the
state between chunks. The parallel form trains like a transformer, the recurrent form
decodes in constant memory, and the chunkwise form handles long sequences in between.
Each head gets its own :math:`\gamma = 1 - 2^{-5-h}`.

Check the three forms, look at the decay mask, and measure recall against distance.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Three forms, one answer
# -----------------------

rng = np.random.default_rng(0)
T, d, gamma = 20, 6, 0.9
q, k, v = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, 4))
par = rc.retention_parallel(q, k, v, gamma)
rnn = rc.retention_recurrent(q, k, v, gamma)
assert np.allclose(par, rnn.outputs)
for chunk in (1, 3, 4, 7, 20):
    chunked = rc.retention_chunkwise(q, k, v, gamma, chunk=chunk)
    assert np.allclose(chunked.outputs, par)
    assert np.allclose(chunked.state, rnn.state)

D = rc.decay_mask(T, gamma)
n, m = np.indices((T, T))
assert np.allclose(D, np.where(n >= m, gamma ** (n - m).astype(float), 0.0))
assert np.allclose(par, (q @ k.T * D) @ v)

# %%
# Multi-scale decays
# ------------------

gammas = rc.retnet_decays(4)
assert np.allclose(gammas, 1 - 2.0 ** (-5 - np.arange(4)))
print("head decays:", gammas)

# %%
# Recall falls with distance
# --------------------------
# Store 16 pairs and query the pair written ``distance`` steps before the end. A decay
# of 0.8 shrinks old pairs until newer ones drown them out; softmax attention does
# not care how far back a pair is.

curve = rc.recall_vs_distance(16, (0, 2, 4, 8, 15), methods=("softmax", "retention"))
print(dict(zip(curve.x.tolist(), curve.of("retention").tolist(), strict=True)))
assert np.all(curve.of("softmax") == 1.0)
assert curve.of("retention")[0] > curve.of("retention")[-1]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_heatmap(D, ax=axes[0], title=f"decay mask, gamma = {gamma}")
plots.plot_recall_curve(curve, ax=axes[1], xlabel="distance to queried pair")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that with :math:`\gamma = 1` retention equals unnormalized linear attention with
# the identity feature map.
#
# A worked solution is in :doc:`/exercises/recurrent`.
