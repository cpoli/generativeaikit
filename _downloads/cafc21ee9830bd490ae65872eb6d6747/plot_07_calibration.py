r"""
Calibration and temperature scaling (2017)
==========================================

Guo, Pleiss, Sun and Weinberger showed that modern deep networks are
overconfident and that one scalar fixes most of it: divide the logits by a
temperature :math:`T` fitted on held-out data,

.. math::

   \hat p = \mathrm{softmax}(z / T), \qquad
   \mathrm{ECE} = \sum_{m} \frac{|B_m|}{n} \big|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\big|,

where :math:`B_m` are confidence bins. Since dividing by :math:`T` keeps the
argmax, accuracy does not change.

The logits here are synthetic: drawn so that ``softmax(z / 2.5)`` is the
true class distribution, so the uncalibrated model is overconfident and the
right temperature is known.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import softmax
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
fit_set = ev.synthetic_logits(5000, 10, 2.5, seed=0)
test = ev.synthetic_logits(5000, 10, 2.5, seed=1)

# %%
# Fit :math:`T` on one set, evaluate on another
# ---------------------------------------------

ts = ev.fit_temperature(fit_set.logits, fit_set.labels)
before = ev.reliability_diagram(softmax(test.logits), test.labels)
after = ev.reliability_diagram(softmax(test.logits / ts.temperature), test.labels)
print(f"T = {ts.temperature:.3f}; ECE {before.ece:.3f} -> {after.ece:.3f}")
assert abs(ts.temperature - 2.5) < 0.2 and after.ece < before.ece / 3

# %%
# An independent check
# --------------------
# The hand-written gradient is zero at the fitted temperature, and a grid
# search over :math:`T` finds the same minimum.

grid = np.linspace(1.5, 3.5, 401)
losses = [ev.nll(fit_set.logits, fit_set.labels, t) for t in grid]
assert abs(grid[int(np.argmin(losses))] - ts.temperature) < 0.01
assert abs(ev.nll_temperature_gradient(fit_set.logits, fit_set.labels, ts.temperature)) < 1e-5

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
plots.plot_reliability(before, ax=axes[0])
plots.plot_reliability(after, ax=axes[1])
axes[0].set_title(f"before: ECE {before.ece:.3f}")
axes[1].set_title(f"T = {ts.temperature:.2f}: ECE {after.ece:.3f}")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# ECE depends on the number of bins. Plot ECE against ``bins`` from 5 to 100
# for the calibrated test set, and explain why it rises even though the
# model is perfectly calibrated by construction.
#
# A worked solution is in :doc:`/exercises/evaluation`.
