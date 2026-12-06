r"""
Scratchpads (2021)
==================

Nye et al. trained transformers to write intermediate computations before the
answer. For addition the scratchpad has one step per column,

.. math::

   a_i + b_i + c_i = s_i, \qquad c_{i+1} = \lfloor s_i / 10 \rfloor,

from the units up, so each predicted character depends on a few nearby characters
instead of on every digit of both operands at once. Trained on the same problems for
the same number of steps, the scratchpad model learns three-digit addition that the
direct model cannot.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
test = R.addition(200, 3, seed=9)[0]

# %%
# Two formats, one budget
# -----------------------
# 4000 three-digit sums, 800 steps each, as ``"47+51=98."`` or as
# ``"47+51=[7+1+0=8,4+5+0=9]98."``.
acc = {}
for style in ("direct", "scratchpad"):
    prompts, completions = R.addition(4000, 3, style, seed=0)
    print(f"{style}: {prompts[0]}{completions[0]}")
    model = R.train_lm(prompts, completions, 800, seed=0, context=40)
    acc[style] = R.accuracy(model, test, max_new=30)
    print(f"  accuracy after 800 steps: {acc[style]:.3f}")
assert acc["scratchpad"] > acc["direct"] + 0.15

# %%
# The scratchpad model trained longer
# -----------------------------------
# The bundled ``scratch`` checkpoint, 3000 steps on 8000 problems, writes every step
# correctly.
scratch = R.load_model("scratch")
print(R.complete(scratch, ["547+268="])[0])
acc["scratchpad, 3000 steps"] = R.accuracy(scratch, test)
print(f"accuracy: {acc['scratchpad, 3000 steps']:.3f}")
assert acc["scratchpad, 3000 steps"] > 0.98

table = R.AccuracyTable(np.array([3]), {k: np.array([v]) for k, v in acc.items()})
ax = plots.plot_accuracy_bars(table)
ax.set_title("three-digit addition")
plt.show()

# %%
# Exercise
# --------
# Count the scratchpad characters the ``scratch`` model writes for a three-digit sum,
# and compare them with the direct answer. How many forward passes does each format
# spend on one problem?
#
# A worked solution is in :doc:`/exercises/reasoning`.
