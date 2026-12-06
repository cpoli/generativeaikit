r"""
Transformers are RNNs: linear attention (2020)
==============================================

Katharopoulos and colleagues replaced the softmax similarity by a kernel
:math:`\phi(q)\cdot\phi(k)` with :math:`\phi = \operatorname{elu} + 1`. Causal
attention then factors through a running state,

.. math::

   S_t = S_{t-1} + \phi(k_t)^\top v_t, \quad z_t = z_{t-1} + \phi(k_t), \quad
   o_t = \frac{\phi(q_t) S_t}{\phi(q_t)\cdot z_t},

so generation costs :math:`O(1)` per token instead of :math:`O(t)`. The same outputs
come from a masked :math:`T\times T` product, which trains in parallel. The price is
that every key is smeared over a fixed-size state.

Check the two forms against each other and a brute-force loop, then measure recall.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The recurrent and parallel forms agree
# --------------------------------------

rng = np.random.default_rng(0)
T, d = 24, 8
q, k, v = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, d))
rnn = rc.linear_attention_recurrent(q, k, v)
par = rc.linear_attention_parallel(q, k, v)
assert np.allclose(rnn.outputs, par)

phi_q, phi_k = rc.feature_map(q), rc.feature_map(k)
assert np.allclose(phi_q, np.where(q > 0, q + 1, np.exp(q)))
brute = np.zeros_like(v)
for t in range(T):
    w = phi_k[: t + 1] @ phi_q[t]
    brute[t] = w @ v[: t + 1] / w.sum()
assert np.allclose(par, brute, atol=1e-8)
assert np.allclose(rnn.state, phi_k.T @ v)

# %%
# Attention weights
# -----------------
# Softmax attention is sharp; the linear kernel spreads weight over every past key.

W_lin = np.tril(phi_q @ phi_k.T)
W_lin /= W_lin.sum(axis=1, keepdims=True)
z = np.where(np.tril(np.ones((T, T))) > 0, q @ k.T / np.sqrt(d), -np.inf)
W_soft = np.exp(z - z.max(axis=1, keepdims=True))
W_soft /= W_soft.sum(axis=1, keepdims=True)
assert np.allclose(W_soft @ v, rc.softmax_attention(q, k, v))
print(
    "mean max weight: softmax",
    W_soft.max(axis=1).mean().round(2),
    " linear",
    W_lin.max(axis=1).mean().round(2),
)
assert W_soft.max(axis=1).mean() > W_lin.max(axis=1).mean()

# %%
# Associative recall
# ------------------
# Store key-value pairs and query one key. The normalized linear memory is the worst
# of the family: its read is an average, so one pair is already blurred by the rest.

curve = rc.recall_vs_pairs((4, 8, 16, 32, 64), methods=("softmax", "linear"))
assert np.all(curve.of("softmax") == 1.0) and curve.of("linear")[0] < 1.0

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_heatmap(W_soft, ax=axes[0], title="softmax attention")
plots.plot_heatmap(W_lin, ax=axes[1], title="linear attention (elu + 1)")
plots.plot_recall_curve(curve, ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Run the parallel form with ``feature="identity"`` and ``normalize=False``; show it
# equals :func:`~generativeaikit.recurrent.fast_weights`.
#
# A worked solution is in :doc:`/exercises/recurrent`.
