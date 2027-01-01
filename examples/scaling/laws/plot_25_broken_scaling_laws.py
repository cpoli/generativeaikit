r"""
Broken neural scaling laws (2022)
=================================

A power law is a straight line on logarithmic axes, and many curves are not: they bend,
stall, or rise before they fall. Caballero et al. join power laws with smooth breaks,

.. math:: y = a + b\, x^{-c_0} \prod_{i=1}^{K}
          \left(1 + \left(\frac{x}{d_i}\right)^{1/f_i}\right)^{-c_i f_i},

where break :math:`i` sits at :math:`d_i`, has width :math:`f_i`, and changes the exponent by
:math:`-c_i`. The exponent may change sign, which covers double descent.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# A curve that no power law fits
# ------------------------------
# Take the epoch-wise double descent of a linear model: down, up, down and up again.
times = np.geomspace(0.1, 1e5, 40)
test = sc.epoch_wise_curve(times).test_error
fits = {k: sc.fit_broken_power_law(times, test, breaks=k, starts=20) for k in (0, 1, 2, 4)}
for k, fit in fits.items():
    print(f"{k} breaks: error {100 * fit.rmse:.1f}%")
assert fits[0].rmse > 0.1
assert fits[4].rmse < 0.01

# %%
# Four breaks
# -----------
# One break is not enough, because the curve turns three times. Four follow it to within a
# percent, with :math:`3K + 2 = 14` constants for 40 points.
turns = np.count_nonzero(np.diff(np.sign(np.diff(fits[4].predict(times)[times < 3e3]))))
print(f"breaks at {np.round(fits[4].d, 1)}, {turns} turning points")
assert turns == 3

fig, ax = plt.subplots(figsize=(6.6, 4.2))
ax.loglog(times, test, "o", color="0.5", label="test error")
grid = np.geomspace(0.1, 1e5, 400)
for k, style in ((0, "--"), (1, "-."), (4, "-")):
    name = "power law" if k == 0 else f"{k} break" + "s" * (k > 1)
    ax.loglog(grid, fits[k].predict(grid), style, label=name)
ax.set_yticks([0.7, 1.0, 1.5], ["0.7", "1.0", "1.5"])
ax.minorticks_off()
ax.set(xlabel="training time", ylabel="test error", title="Power laws with breaks")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Extra breaks always fit better. Fit 0 to 2 breaks to the odd points of a smooth crossover,
# :math:`y = 1 / (1 + (x/100)^2)` with 2% noise, and compare the errors on the even points.
#
# A worked solution is in :doc:`/exercises/scaling`.
