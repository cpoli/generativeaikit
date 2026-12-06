r"""
Training compute-optimal large language models (2022)
=====================================================

Hoffmann and colleagues at DeepMind trained over 400 models and asked how a compute
budget :math:`C \approx 6ND` should be split between parameters and tokens. Their
approach 2 fits a parabola to each isoFLOP slice and reads off its minimum; approach 3
fits one surface to every run,

.. math::

   L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},
   \qquad N_{\mathrm{opt}} \propto C^{a},\; a = \frac{\beta}{\alpha + \beta},

with a Huber loss on :math:`\log L`. Both gave :math:`a \approx 0.5`: parameters and
tokens should grow together, so Gopher (280B parameters, 300B tokens) was too big for its
data. Here both approaches run on the 33-run ``isoflop`` checkpoint, with a bootstrap
over runs for the uncertainty in :math:`a`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
sweep = sc.checkpoint_sweep()
N, D, L = sweep.params, sweep.tokens, sweep.loss

# %%
# Approach 2: isoFLOP minima
# --------------------------
# Every budget's curve has its minimum inside the sampled sizes, and the optimum moves
# to larger models as the budget grows.

iso = sc.fit_isoflop(sweep)
for C, n, loss in zip(iso.budgets, iso.N_opt, iso.loss_opt, strict=True):
    print(f"C = {C:.0e}: N_opt = {n:7.0f}, loss {loss:.3f}")
print(f"approach 2: a = {iso.a:.2f}")
assert np.all(np.diff(iso.N_opt) > 0) and np.all(np.diff(iso.loss_opt) < 0)
assert 0.3 < iso.a < 1.2

# %%
# Approach 3: one surface, with a bootstrap
# -----------------------------------------
# The surface fit gives :math:`a` near Chinchilla's one half. Resampling the 33 runs
# with replacement and refitting shows how loosely so few runs pin it down; the two
# approaches disagree by more than the interval, as Besiroglu et al. (2024) also found
# for the published Chinchilla fits.

fit = sc.fit_chinchilla(N, D, L)
boot = sc.bootstrap_chinchilla(N, D, L, n_boot=100, seed=0)
lo, hi = boot.interval("a", 0.8)
print(f"approach 3: E = {fit.E:.2f}, alpha = {fit.alpha:.2f}, beta = {fit.beta:.2f}")
print(f"a = {fit.a:.2f}, 80% bootstrap interval [{lo:.2f}, {hi:.2f}]")
assert 0.3 < fit.a < 0.6 and lo < fit.a < hi
assert 1.0 < fit.E < float(L.min())
assert iso.a > hi
N_opt, D_opt = fit.optimal(1e12)
print(
    f"at C = 1e12: N_opt = {float(N_opt):.0f}, D_opt = {float(D_opt):.3g} "
    f"({float(D_opt / N_opt):.0f} tokens per parameter)"
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_isoflop(sweep, ax1, fit=iso, title="isoFLOP slices")
plots.plot_bootstrap(boot, "a", ax2, level=0.8, reference=0.5, title="bootstrap of a (approach 3)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Drop the smallest budget, refit the surface and compare :math:`a`. How far does one
# budget move it?
#
# A worked solution is in :doc:`/exercises/scaling`.
