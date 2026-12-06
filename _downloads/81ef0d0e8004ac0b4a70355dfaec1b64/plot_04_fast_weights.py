r"""
Fast weights: a matrix written by outer products (1992)
=======================================================

Jürgen Schmidhuber let a slow network program the weights of a fast one. At each step
the slow net emits a key :math:`k_t`, a value :math:`v_t` and a query :math:`q_t`; the
fast weight matrix adds their outer product and is read by the query,

.. math::

   W_t = W_{t-1} + k_t^\top v_t, \qquad o_t = q_t W_t .

Schlag, Irie and Schmidhuber (2021) noticed that this is linear attention without the
softmax. A sum of outer products stores pairs exactly only while the keys are
orthogonal; with more pairs than dimensions, every read picks up crosstalk.

Check the recurrence against an explicit sum, then watch crosstalk set in.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The fast weights are a running sum of outer products
# ----------------------------------------------------

rng = np.random.default_rng(0)
T, d = 12, 6
q, k, v = rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, 3))
out = rc.fast_weights(q, k, v)
for t in range(T):
    W_t = sum(np.outer(k[i], v[i]) for i in range(t + 1))
    assert np.allclose(out.outputs[t], q[t] @ W_t)
assert np.allclose(out.state, k.T @ v)

# %%
# Exact with orthogonal keys, crosstalk without
# ---------------------------------------------
# With orthonormal keys every stored value comes back exactly. Random unit keys in 16
# dimensions interfere, and the read error grows with the number of pairs.

d = 16
basis = np.linalg.qr(rng.normal(size=(d, d)))[0]
values = rng.normal(size=(d, 4))
exact = rc.fast_weights(basis, basis, values)
assert np.allclose(exact.outputs[-1], basis[-1] @ (basis.T @ values))
assert np.allclose(basis @ exact.state, values)

counts = np.array([2, 4, 8, 16, 32, 64])
errors = []
for P in counts:
    keys = rc.key_embeddings(int(P), d, seed=1)
    vals = rng.normal(size=(int(P), 4))
    W = rc.fast_weights(keys, keys, vals).state
    errors.append(np.mean(np.linalg.norm(keys @ W - vals, axis=1) / np.linalg.norm(vals, axis=1)))
errors_arr = np.array(errors)
table = dict(zip(counts.tolist(), np.round(errors_arr, 2).tolist(), strict=True))
print("relative read error:", table)
assert errors_arr[0] < errors_arr[-1] and errors_arr[-1] > 1.0

# %%
# Recall against softmax attention
# --------------------------------
# The same story on the associative recall task: softmax attention keeps every pair;
# the additive memory degrades once the pairs outnumber the 16 dimensions.

curve = rc.recall_vs_pairs((4, 8, 16, 32, 64), methods=("softmax", "additive"))
assert np.all(curve.of("softmax") == 1.0) and curve.of("additive")[-1] < 0.8

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curves(
    {"additive memory": errors_arr},
    x=counts,
    ax=axes[0],
    xlabel="stored pairs",
    ylabel="relative read error",
)
axes[0].axvline(d, color="grey", ls=":")
axes[0].set_xscale("log", base=2)
plots.plot_recall_curve(curve, ax=axes[1])
axes[1].set_xscale("log", base=2)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that rescaling every key by 2 rescales every read by 4, so the additive memory
# has no notion of "how much" has been written.
#
# A worked solution is in :doc:`/exercises/recurrent`.
