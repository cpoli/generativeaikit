r"""
Learning curves: asymptotic values and rate of convergence (1993)
=================================================================

Cortes, Jackel, Solla, Vapnik and Denker wanted to know how good a classifier would be
with far more data, without collecting it. Their observation: the training error
*rises* towards the large-data error :math:`a` while the test error *falls* towards it,
both as power laws,

.. math::

   E_{\text{test}}(n) = a + b\,n^{-\alpha}, \qquad
   E_{\text{train}}(n) = a - c\,n^{-\beta},

so fitting the two together, with a shared :math:`a`, pins the asymptote from a few
small runs. Here the "classifier" is least squares in ten dimensions with unit noise,
whose large-data error is exactly the noise variance, :math:`a = 1`. The fit sees only
:math:`n \le 160`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
sizes = np.array([40, 56, 80, 120, 160, 320, 640, 1280])
curve = sc.least_squares_curve(sizes, dim=10, noise=1.0, trials=1000, seed=0)
small = sizes <= 160
fit = sc.fit_cortes(sizes[small], curve.train_error[small], curve.test_error[small])

# %%
# Extrapolating the asymptote
# ---------------------------
# Neither curve alone has reached 1 at :math:`n = 160`: the test error is still about
# 7 % above it and the training error 6 % below. The joint fit lands within a few
# percent, and its extrapolation tracks the held-back larger runs.

last = curve.train_error[small][-1], curve.test_error[small][-1]
print(f"at n = 160: train {last[0]:.3f}, test {last[1]:.3f}")
print(
    f"fitted asymptote a = {fit.asymptote:.3f} (true 1); alpha = {fit.alpha:.2f}, "
    f"beta = {fit.beta:.2f}"
)
held = ~small
gap = np.max(np.abs(fit.test(sizes[held]) / curve.test_error[held] - 1))
print(f"largest relative error on the held-back sizes: {gap:.3f}")
assert abs(fit.asymptote - 1) < 0.04 and gap < 0.03
assert last[0] < 0.96 and last[1] > 1.04

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_learning_curve(curve, ax, title="least squares, d = 10, unit noise", log=False)
grid = np.geomspace(sizes[0], sizes[-1], 100)
ax.plot(grid, fit.test(grid), ":", c="k", label="joint fit (n ≤ 160)")
ax.plot(grid, fit.train(grid), ":", c="k")
ax.axhline(fit.asymptote, c="k", lw=0.5)
ax.axvline(160, c="#94a3b8", lw=0.5)
ax.set_xscale("log")
ax.set_ylim(0.7, 1.4)
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Fit the asymptote from the test curve alone, with
# ``fit_power_law(sizes[small], curve.test_error[small])``. How far off is its ``E``,
# and why does the training curve help?
#
# A worked solution is in :doc:`/exercises/scaling`.
