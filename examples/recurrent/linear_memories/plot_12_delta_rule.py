r"""
Linear transformers are secretly fast weight programmers (2021)
===============================================================

Schlag, Irie and Schmidhuber showed that linear attention is Schmidhuber's 1992 fast
weight memory, and that its additive write cannot overwrite a stored association.
They replaced it by the delta rule of Widrow and Hoff: read what the key currently
retrieves, and write only the error,

.. math::

   S_t = S_{t-1} + \beta_t\, k_t^\top \big(v_t - k_t S_{t-1}\big), \qquad
   o_t = q_t S_t .

With :math:`\beta = 1` and a unit key the old value is erased exactly.

Store eight pairs, then rewrite four of them with new values.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Write, then overwrite
# ---------------------

rng = np.random.default_rng(0)
keys = np.eye(8)
V1, V2 = rng.normal(size=(8, 4)), rng.normal(size=(4, 4))
k = np.vstack([keys, keys[:4]])
v = np.vstack([V1, V2])
target = np.vstack([V2, V1[4:]])

additive = rc.fast_weights(k, k, v).state
delta = rc.delta_rule_recurrent(k, k, v, beta=1.0).state
err_add = np.abs(keys @ additive - target).max()
err_delta = np.abs(keys @ delta - target).max()
print(f"max error after overwrite: additive {err_add:.2f}, delta rule {err_delta:.1e}")
assert err_add > 1.0 and err_delta < 1e-12
assert np.allclose(keys[:4] @ additive, V1[:4] + V2)

# %%
# One step by hand
# ----------------

S = np.zeros((8, 4))
for t in range(len(k)):
    S = S + np.outer(k[t], v[t] - k[t] @ S)
assert np.allclose(S, delta)

# %%
# Overwriting is not capacity
# ---------------------------
# On distinct random keys there is nothing to overwrite, and each delta write partly
# erases older pairs whose keys overlap the new one. The delta rule then recalls no
# better than the additive memory; both fall far below softmax attention once the
# pairs outnumber the 16 dimensions.

curve = rc.recall_vs_pairs((4, 8, 16, 32, 64), methods=("softmax", "additive", "delta"))
assert np.all(curve.of("softmax") == 1.0)
assert curve.of("delta")[-1] <= curve.of("additive")[-1] < 0.6

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_heatmap(
    np.abs(keys @ additive - target),
    ax=axes[0],
    title="additive: read error",
    xlabel="value dim",
    ylabel="key",
)
plots.plot_heatmap(
    np.abs(keys @ delta - target),
    ax=axes[1],
    title="delta rule: read error",
    xlabel="value dim",
    ylabel="key",
)
plots.plot_recall_curve(curve, ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Repeat the overwrite with ``beta=0.5``. Show that the error on the rewritten keys
# halves with every further repetition of the second write.
#
# A worked solution is in :doc:`/exercises/recurrent`.
