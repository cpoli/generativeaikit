r"""
Least-to-most prompting (2022)
==============================

Zhou et al. split a hard problem into a sequence of easier subproblems and solved
them in order, feeding each answer into the next prompt. A sum of :math:`m` terms
becomes the chain

.. math::

   s_1 = a_1 + a_2, \qquad s_j = s_{j-1} + a_{j+1}, \quad j = 2, \dots, m - 1,

of two-operand additions, the only kind the scratchpad model was trained on. The
model cannot read a three-term sum at all, but the decomposition generalises to as
many terms as we like, with errors compounding slowly.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("scratch")

# %%
# Asked directly, the model is lost
# ---------------------------------
print("12+34+56= ->", R.complete(model, ["12+34+56="], max_new=30)[0])

# %%
# Decomposed, it adds any number of terms
# ---------------------------------------
terms = [2, 3, 4, 5, 6]
acc = []
for m in terms:
    operands = R.sum_problems(200, m, 2, seed=m)
    totals = R.least_to_most(model, operands)
    acc.append(float(np.mean(totals == operands.sum(axis=1))))
    print(f"{m} terms: {acc[-1]:.3f}")
assert acc[0] > 0.9 and acc[-1] > 0.75
assert acc[-1] < acc[0]

table = R.AccuracyTable(np.array(terms), {"least-to-most": np.array(acc)})
ax = plots.plot_accuracy_table(table, xlabel="terms")
ax.set_title("sums of two-digit terms")
plt.show()

# %%
# Exercise
# --------
# Assuming each subproblem fails independently with the two-term error rate, predict
# the accuracy for six terms. Is the measured value above or below the prediction?
#
# A worked solution is in :doc:`/exercises/reasoning`.
