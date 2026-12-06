r"""
Scaling laws for neural language models (2020)
==============================================

Kaplan and colleagues at OpenAI trained Transformers from 768 to 1.5 billion
non-embedding parameters on up to 23 billion tokens and found that one formula covers
both the model-limited and the data-limited regime,

.. math::

   L(N, D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D}
             + \frac{D_c}{D}\right]^{\alpha_D},

with :math:`\alpha_N \approx 0.076` and :math:`\alpha_D \approx 0.095`. Here the same
formula is fitted to the 33 runs of the ``isoflop`` checkpoint: character models with
``d_model`` from 4 to 64 on Shakespeare, each trained at one of four compute budgets.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling
sweep = sc.checkpoint_sweep()
N, D, L = sweep.params, sweep.tokens, sweep.loss
fit = sc.fit_kaplan(N, D, L)

# %%
# One formula, two limits
# -----------------------
# Small models stop improving however long they train (the :math:`N` term dominates),
# while large models at a fixed budget see too few tokens (the :math:`D` term). Both
# exponents land near a tenth, as Kaplan's did.

print(f"N_c = {fit.N_c:.3g}, D_c = {fit.D_c:.3g}")
print(f"alpha_N = {fit.alpha_N:.3f}, alpha_D = {fit.alpha_D:.3f}, rmse = {fit.rmse:.3f}")
assert fit.rmse < 0.06
assert 0.03 < fit.alpha_N < 0.3 and 0.03 < fit.alpha_D < 0.3


def kaplan(n: np.ndarray, d: np.ndarray) -> np.ndarray:
    return ((fit.N_c / n) ** (fit.alpha_N / fit.alpha_D) + fit.D_c / d) ** fit.alpha_D


# %%
# Where it misses
# ---------------
# The rmse is in log loss. In nats the typical miss is a few hundredths, but the
# smallest-data runs at each budget miss by up to a quarter of a nat: with no floor, one
# power law in :math:`D` cannot bend both towards guessing and towards an irreducible
# loss. Chinchilla's form adds that floor.

residual = np.abs(kaplan(N, D) - L)
print(f"median miss {np.median(residual):.3f} nats, largest {residual.max():.3f}")
assert np.median(residual) < 0.1

fig, ax = plt.subplots(figsize=(6, 4))
sizes = np.unique(N)
colours = plt.get_cmap("viridis")(np.linspace(0.1, 0.9, sizes.size))
for n, colour in zip(sizes, colours, strict=True):
    on = np.equal(N, n)
    order = np.argsort(D[on])
    d_grid = np.geomspace(D[on].min(), D[on].max(), 20)
    ax.loglog(D[on][order], L[on][order], "o", c=colour, label=f"N = {n:.0f}")
    ax.loglog(d_grid, kaplan(np.full_like(d_grid, n), d_grid), c=colour)
ax.set(xlabel="training tokens D", ylabel="validation loss", title="Kaplan L(N, D)")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Kaplan's formula has no irreducible term. Fit ``sc.fit_chinchilla`` to the same runs
# and compare the two fits' rmse.
#
# A worked solution is in :doc:`/exercises/scaling`.
