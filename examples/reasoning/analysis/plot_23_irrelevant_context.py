r"""
Irrelevant context (2023)
=========================

Shi et al. added one irrelevant sentence to grade-school problems, and GSM-Symbolic
(Mirzadeh et al. 2024) added clauses that sound relevant but change nothing. Language models
answered far fewer problems correctly, often by using the number that did not matter.

Here a problem has four clauses. ``+2`` counts and ``#2`` does not, and the model writes the
running total

.. math::

   s_i = s_{i-1} + r_i d_i, \qquad r_i \in \{0, 1\}.

If every problem in training has :math:`r_i = 1`, the rule "add every number" fits the data
perfectly, and nothing tells the model that the mark before the number matters.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning

# %%
# Problems with and without irrelevant clauses
# --------------------------------------------
for k in (0, 1, 2):
    data = R.clause_problems(1, (k,), seed=1)
    print(k, data.prompts[0], data.completions[0])

# %%
# Two training sets
# -----------------
# The first never shows an irrelevant clause. The second has 0 to 3 of them.
clean = R.distractor_table(R.train_clauses((0,), seed=0))
mixed = R.distractor_table(R.train_clauses((0, 1, 2, 3), seed=0))
for name, table in (("clean", clean), ("mixed", mixed)):
    print(name, {k: np.round(v, 2).tolist() for k, v in table.accuracy.items()})

assert clean.accuracy["correct"][0] > 0.95
assert clean.accuracy["correct"][1:].max() < 0.05
assert clean.accuracy["adds every number"].min() > 0.95
assert mixed.accuracy["correct"].min() > 0.95

# %%
# It adds what it should ignore
# -----------------------------
rows = {
    "trained without irrelevant clauses": clean.accuracy["correct"],
    "trained with them": mixed.accuracy["correct"],
}
ax = plots.plot_accuracy_table(
    R.AccuracyTable(clean.settings, rows), xlabel="irrelevant clauses out of four"
)
ax.set_xticks(clean.settings)
ax.set_title("one irrelevant clause is enough")
plt.show()

# %%
# Exercise
# --------
# Train with ``irrelevant=(0, 1)``, so that the model never sees two irrelevant clauses in
# one problem. Does it learn to ignore the mark wherever it appears?
#
# A worked solution is in :doc:`/exercises/reasoning`.
