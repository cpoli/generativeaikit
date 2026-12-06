r"""
Statistical mechanics of learning (1992)
========================================

Seung, Sompolinsky and Tishby computed the generalization error of a perceptron that
learns a teacher perceptron from :math:`P` random examples in :math:`N` dimensions. In
the thermodynamic limit the error depends only on the load :math:`\alpha = P / N`, and
for the Hebb rule :math:`w = \sum_\mu y_\mu x_\mu` it has a closed form,

.. math::

   \varepsilon(\alpha) = \frac{1}{\pi}\arccos R, \qquad
   R^2 = \frac{2\alpha/\pi}{1 + 2\alpha/\pi},
   \qquad \varepsilon \sim \frac{1}{\sqrt{2\pi\alpha}}\ (\alpha \to \infty).

A learning curve that is a power law in the amount of data, derived rather than
fitted. A perceptron trained to zero training error does better: its error falls as
:math:`\alpha^{-1}`. Both curves here are simulated at :math:`N = 50`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
alphas = np.geomspace(0.5, 32, 8)
hebb = sc.teacher_student_curve(alphas, rule="hebb", trials=20, seed=0)
perceptron = sc.teacher_student_curve(alphas, rule="perceptron", trials=10, seed=0)

# %%
# Theory against simulation
# -------------------------
# The simulated Hebb error sits on the replica formula; the perceptron, which keeps
# correcting its mistakes, pulls ahead as the load grows.

gap = np.max(np.abs(hebb.test_error - sc.hebb_theory(alphas)))
slope = sc.fit_power_law(alphas[3:], hebb.test_error[3:], irreducible=False).alpha
slope_p = sc.fit_power_law(alphas[3:], perceptron.test_error[3:], irreducible=False).alpha
print(f"largest Hebb gap to theory {gap:.3f}; exponents Hebb {slope:.2f}, perceptron {slope_p:.2f}")
assert gap < 0.03 and 0.3 < slope < 0.7 and slope_p > slope
assert perceptron.test_error[-1] < hebb.test_error[-1]

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_learning_curve(hebb, ax, title="teacher-student perceptron, N = 50")
ax.loglog(alphas, perceptron.test_error, "^-", c="#16a34a", label="perceptron rule")
ax.set_xlabel(r"load $\alpha = P / N$")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Expand the Hebb formula for large :math:`\alpha` and check the
# :math:`1/\sqrt{2\pi\alpha}` tail against ``hebb_theory``. At what load is the
# asymptote within 5 % of the exact error?
#
# A worked solution is in :doc:`/exercises/scaling`.
