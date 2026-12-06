r"""
Resolving discrepancies in compute-optimal scaling (2024)
=========================================================

Kaplan et al. found :math:`N_{\mathrm{opt}} \propto C^{0.73}`; Chinchilla found
:math:`C^{0.5}`. Porian and colleagues reproduced both and traced most of the gap to
three choices in Kaplan's setup, the first being the compute count itself: Kaplan's
:math:`N` leaves out the output projection, whose :math:`d_{\mathrm{model}} \cdot V`
parameters are a large share of a small model,

.. math::

   C_{\mathrm{Kaplan}} = 6ND
   \qquad\text{versus}\qquad
   C = 6\,(N + d_{\mathrm{model}} V)\,D.

(The other two, learning-rate warmup and per-size tuning, are not swept here.) In the
``isoflop`` checkpoint the head is 68% of the smallest model and 5% of the largest, so
the same runs are refitted with and without it.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
sweep = sc.checkpoint_sweep()
share = sweep.head_params / sweep.params
print(f"head / non-embedding params: {share.max():.0%} down to {share.min():.0%}")
assert share.max() > 0.5 and share.min() < 0.1

# %%
# Counting the head
# -----------------
# Including the head moves every isoFLOP optimum to a 20-35% larger model. The share
# falls as models grow, so leaving it out makes the exponent look steeper. Approach 3
# shows this: its :math:`a` drops when the head is counted, the direction Porian et al.
# report. The slope through approach 2's four parabola vertices barely moves: with optima
# spanning less than two decades, the head alone does not close a 0.82 versus 0.5 gap.

kaplan_iso = sc.fit_isoflop(sweep)
porian_iso = sc.fit_isoflop(sweep, with_head=True)
N_all = sweep.params + sweep.head_params
kaplan_fit = sc.fit_chinchilla(sweep.params, sweep.tokens, sweep.loss)
porian_fit = sc.fit_chinchilla(N_all, sweep.tokens, sweep.loss)
ratio = porian_iso.N_opt / kaplan_iso.N_opt
print("N_opt with head / without: " + " ".join(f"{r:.2f}" for r in ratio))
print(f"approach 2: a = {kaplan_iso.a:.3f} without head, {porian_iso.a:.3f} with")
print(f"approach 3: a = {kaplan_fit.a:.3f} without head, {porian_fit.a:.3f} with")
assert np.all((ratio > 1.1) & (ratio < 1.4))
assert abs(porian_iso.a - kaplan_iso.a) < 0.05
assert porian_fit.a < kaplan_fit.a

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_power_law(
    kaplan_iso.budgets,
    kaplan_iso.N_opt,
    ax1,
    label="non-embedding N",
    xlabel="compute C",
    ylabel="N_opt",
    title="isoFLOP optima",
)
plots.plot_power_law(porian_iso.budgets, porian_iso.N_opt, ax1, label="N + head", colour="#dc2626")
ax1.legend()
sizes = np.unique(sweep.params)
plots.plot_series(
    sizes,
    {"head share": np.unique(share)[::-1]},
    ax2,
    xlabel="non-embedding N",
    ylabel="d_model V / N",
    title="head share",
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Refit approach 3 counting only half the head, ``sweep.params + sweep.head_params / 2``.
# Does :math:`a` land between the two fits?
#
# A worked solution is in :doc:`/exercises/scaling`.
