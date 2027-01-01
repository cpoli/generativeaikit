r"""
The theory of Hopfield capacity (1985)
======================================

Hopfield had found by simulation that recall fails near :math:`P \approx 0.14N`. Daniel
Amit, Hanoch Gutfreund and Haim Sompolinsky derived the number with the statistical
mechanics of spin glasses. The patterns that are *not* being recalled act on each neuron
as Gaussian noise, and recall is possible as long as the equations for the overlap
:math:`m` with the stored pattern,

.. math::

   m = \operatorname{erf}(y), \qquad
   \sqrt{2\alpha} = \frac{\operatorname{erf}(y)}{y} - \frac{2}{\sqrt\pi}\, e^{-y^2},
   \qquad \alpha = \frac PN,

have a solution with :math:`y > 0`. The right-hand side has a maximum, so above
:math:`\alpha_c \approx 0.138` there is none, and memory fails all at once.

Find the critical load, then compare the theory with simulated networks.
"""

# %%
from math import erf

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The critical load
# -----------------
# Scan the right-hand side of the equation on a grid: its maximum gives
# :math:`\alpha_c`, and the overlap there is still 97%. The network does not fade
# gradually, it drops from nearly perfect recall to none.

y = np.linspace(0.5, 4.0, 20001)
side = np.array([erf(v) / v for v in y]) - 2 / np.sqrt(np.pi) * np.exp(-(y**2))
alpha = side**2 / 2
best = int(np.argmax(alpha))
print(f"grid: alpha_c = {alpha[best]:.4f}, overlap there = {erf(y[best]):.4f}")
assert np.isclose(rc.critical_load(), alpha[best], rtol=1e-6)
assert np.isclose(rc.critical_load(), 0.138, atol=5e-4)
assert np.isclose(erf(y[best]), 0.967, atol=1e-3)

# %%
# Theory against simulation
# -------------------------
# Below the critical load a network of 400 neurons already follows the curve. Above it
# the theory for infinite :math:`N` gives zero, while a finite network that starts *on*
# the pattern keeps part of it: it gets stuck in a nearby spurious state.

loads = np.array([0.03, 0.06, 0.09, 0.11, 0.125, 0.14, 0.155, 0.17, 0.2, 0.25])
theory = np.array([rc.ags_overlap(a) for a in loads])
curves = {N: rc.capacity_curve(N, loads, seed=0, sweeps=12) for N in (100, 400)}
for N, curve in curves.items():
    print(f"N = {N}:", np.round(curve.success, 3))
print("theory: ", np.round(theory, 3))
low = loads <= 0.11
assert np.allclose(curves[400].success[low], theory[low], atol=0.02)
assert curves[400].success[-1] < 0.6 and theory[-1] == 0.0

fine = np.append(np.linspace(0.01, rc.critical_load() * 0.9999, 80), [0.1381, 0.25])
fig, ax = plt.subplots(figsize=(6.5, 4))
plots.plot_capacity(curves[400], ax=ax, critical=round(rc.critical_load(), 3))
ax.lines[0].set_label("simulation, N = 400")
ax.plot(loads, curves[100].success, "s--", color="tab:green", label="simulation, N = 100")
ax.plot(fine, [rc.ags_overlap(a) for a in fine], color="black", label="theory, infinite N")
ax.set_title("Theory puts the end of recall at P/N = 0.138")
ax.legend(loc="lower left")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# At low load the noise on each neuron has variance close to :math:`\alpha`. Show that the
# fraction of wrong bits is then
# :math:`\tfrac12 \operatorname{erfc}\big(1/\sqrt{2\alpha}\big)` and compare it with
# ``ags_overlap`` at loads 0.05 and 0.1.
#
# A worked solution is in :doc:`/exercises/recurrent`.
