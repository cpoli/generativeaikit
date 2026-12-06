r"""
Scaling data-constrained language models (2023)
===============================================

Muennighoff and colleagues asked what happens when the unique text runs out and a
model must see the same tokens again. They found that a few epochs are almost as good
as fresh data and that the value of further repeats decays exponentially: :math:`U`
unique tokens seen for :math:`R = D/U - 1` extra epochs are worth

.. math::

   D' = U + U R^{*} \left(1 - e^{-R/R^{*}}\right)

fresh tokens, with :math:`R^{*} \approx 15` in their fits. We fit the fresh-data curve
:math:`L(D)` on runs over the whole split (at most one epoch), then fit :math:`R^{*}` so
that :math:`L(D')` matches the repeated runs. The ``data`` checkpoint holds a
25k-parameter model trained for five run lengths on five prefixes; the smallest prefix
(4k tokens) overfits, which the formula does not describe, so it is left out.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
t = sc.checkpoint_table("data")
unique, D, L = t["unique"], t["tokens"], t["loss"]
U = unique
full = unique == unique.max()
fresh = sc.fit_power_law(D[full], L[full], irreducible=False)
repeated = (U >= 16_000) & ~full & (D > U)
rep = sc.fit_repetition(U[repeated], D[repeated], L[repeated], fresh)
effective = rep.effective_tokens(U[repeated], D[repeated])

# %%
# Repeated tokens are worth fewer fresh ones
# ------------------------------------------
# Plotted against tokens *seen*, the repeated runs fall off the fresh-data line; plotted
# against effective tokens :math:`D'`, they rejoin it.

print(f"fresh data: L = {fresh.A:.2f} D^-{fresh.alpha:.3f}")
print(f"R* = {rep.R_star:.1f}; rmse in log L of the repeated runs: {rep.rmse:.4f}")
naive = np.sqrt(np.mean((np.log(fresh.predict(D[repeated])) - np.log(L[repeated])) ** 2))
print(f"rmse if repeats counted as fresh tokens: {naive:.4f}")
for u in np.unique(U[repeated]):
    on = U[repeated] == u
    print(
        f"U = {u:>6.0f}: epochs {np.round(D[repeated][on] / u, 1)} -> "
        f"D'/U {np.round(effective[on] / u, 1)}"
    )
assert 5 < rep.R_star < 60
assert rep.rmse < 0.5 * naive
assert np.all(effective <= D[repeated]) and np.all(effective > U[repeated])

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, x, title in (
    (axes[0], D[repeated], "against tokens seen"),
    (axes[1], effective, "against effective tokens D'"),
):
    plots.plot_power_law(
        D[full],
        L[full],
        ax,
        predict=fresh.predict,
        label="fresh data",
        xlabel="tokens",
        title=title,
    )
    ax.loglog(x, L[repeated], "s", c="#dc2626", label="repeated")
    grid = np.geomspace(np.min(x), np.max(D[full]), 50)
    ax.loglog(grid, fresh.predict(grid), "--", c="#2563eb", alpha=0.4)
    ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With the fitted :math:`R^{*}`, how many epochs over 16k unique tokens give 90 % of
# the largest possible :math:`D'`? What :math:`D'` does infinite repetition reach?
#
# A worked solution is in :doc:`/exercises/scaling`.
