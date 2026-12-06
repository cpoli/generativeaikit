r"""
Lost in the middle (2023)
=========================

Liu et al. moved the one relevant document through a long prompt and found that
language models used it best at the start or end of the context and worst in the
middle: a U-shaped curve. Here a tiny transformer does associative recall,

.. math::

   k_1\,v_1\;k_2\,v_2\;\dots\;k_P\,v_P\;q \;\to\; v_i \text{ with } k_i = q,

with the queried pair's position drawn during training from
:math:`w_i \propto e^{-s \min(i, P - 1 - i)}`. Sharpness :math:`s = 0` is uniform;
:math:`s > 0` puts the relevant pair mostly at the edges, as in text where the key
sentence opens or closes a document. Test accuracy is then measured at every position.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Training distributions
# ----------------------

P, K = 6, 8
for s in (0.0, 0.8):
    print(f"s = {s}: query position weights", tl.edge_weights(P, s).round(3).tolist())

# %%
# Accuracy by position
# --------------------
# Six key-value pairs, eight keys and eight values (chance is 1/8), 1500 steps each.

curves = {}
for s in (0.0, 0.8):
    task = tl.recall_at_positions(20000, P, tl.edge_weights(P, s), n_keys=K, n_values=K, seed=0)
    model = tl.train_recall(task, 1500, lr=3e-3, seed=0)
    curves[f"trained with s = {s:g}"] = tl.position_curve(model, P, n_keys=K, n_values=K)
print(f"{model.num_parameters()} parameters")
for name, c in curves.items():
    print(f"{name}: {c.accuracy.round(2).tolist()}")

flat, u = (c.accuracy for c in curves.values())
edges, middle = [0, P - 1], slice(1, P - 1)
assert u[edges].mean() - u[middle].mean() > 0.2
assert np.ptp(flat) < np.ptp(u) and flat[middle].mean() > u[middle].mean()

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_position_curves(curves, ax=ax)
ax.axhline(1 / K, color="0.6", ls=":", label="chance")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The experiment isolates one candidate cause, the training distribution of relevant
# positions. Train with the inverted weights ``1 / tl.edge_weights(P, 0.8)``, normalised
# (relevant pairs mostly in the middle), and predict the curve before you plot it.
#
# A worked solution is in :doc:`/exercises/tools`.
