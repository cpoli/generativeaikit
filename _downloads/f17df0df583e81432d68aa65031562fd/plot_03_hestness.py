r"""
Deep learning scaling is predictable, empirically (2017)
========================================================

Hestness and colleagues at Baidu trained models on growing slices of their data for
translation, language modelling, image classification and speech, tuning the model size
at every slice, and found the same three regions each time: a *small-data* region near
guessing, a *power-law* region

.. math::

   L(U) = E + A\,U^{-\alpha},

and an *irreducible* floor :math:`E`. The exponent depends on the task, not on the
architecture. Here a 25k-parameter character model reads the first :math:`U` tokens of
Shakespeare, as many times as each run needs, and we keep the best of five run lengths
(early stopping) for every :math:`U`. The table comes from the ``data`` checkpoint.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
t = sc.checkpoint_table("data")
unique = np.unique(t["unique"])
best = np.array([np.min(t["loss"][t["unique"] == u]) for u in unique])
fit = sc.fit_power_law(unique, best)

# %%
# The power law and its floor
# ---------------------------
# Each 4x of unique data buys less than the last, and the fit's floor :math:`E` sits a
# few hundredths below the full-data loss: the model, not the data, is now the limit.

for u, L in zip(unique, best, strict=True):
    print(f"U = {u:>8.0f}: best validation loss {L:.3f}")
print(f"fit: E = {fit.E:.3f}, A = {fit.A:.1f}, alpha = {fit.alpha:.2f}, rmse = {fit.rmse:.4f}")
assert np.all(np.diff(best) < 0)
assert fit.rmse < 0.02 and 0.2 < fit.alpha < 1.0
assert 0 < best[-1] - fit.E < 0.1

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_power_law(
    unique,
    best,
    ax,
    predict=fit.predict,
    label="best over run lengths",
    xlabel="unique training tokens U",
    title="d_model = 32 on Shakespeare",
)
ax.axhline(fit.E, c="#94a3b8", ls=":", label=f"E = {fit.E:.2f}")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Fit the same table without the floor, ``fit_power_law(unique, best,
# irreducible=False)``. Which exponent does it report, and what does it predict for
# ten times the full split?
#
# A worked solution is in :doc:`/exercises/scaling`.
