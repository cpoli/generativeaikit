r"""
Zero-shot chain of thought (2022)
=================================

Kojima et al. found that no exemplar is needed: appending "Let's think step by step"
to the question makes a large model write its reasoning, and a second prompt
extracts the answer. The trigger :math:`t` shifts the distribution of completions
towards chains,

.. math::

   p(z \mid x, t) \gg p(z \mid x) \quad \text{for step-by-step } z.

Here the trigger is the single character ``"?"``, which in the mixed training corpus
always precedes a scratchpad. Appended to a bare problem it raises two-digit
accuracy from the direct level to almost every sum right.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("mixed")
problems = R.addition(300, 2, seed=301)[0]

# %%
# With and without the trigger
# ----------------------------
for suffix in ("", R.TRIGGER):
    print(repr(problems[0] + suffix), "->", R.complete(model, [problems[0] + suffix])[0])
acc = {
    "direct": R.accuracy(model, problems),
    "zero-shot CoT": R.accuracy(model, problems, suffix=R.TRIGGER),
}
for name, a in acc.items():
    print(f"{name:14s} {a:.3f}")
assert acc["zero-shot CoT"] > 0.95 > 0.5 > acc["direct"]

# %%
# Where the gain comes from
# -------------------------
# With the trigger nearly every completion opens a scratchpad; without it none does.
out = R.complete(model, [p + R.TRIGGER for p in problems])
opened = float(np.mean([c.startswith("[") for c in out]))
print("scratchpads with the trigger:", opened)
assert opened > 0.95

table = R.AccuracyTable(np.array([2]), {k: np.array([v]) for k, v in acc.items()})
ax = plots.plot_accuracy_bars(table)
ax.set_title("two-digit addition, no exemplar")
plt.show()

# %%
# Exercise
# --------
# Append the trigger to one-digit problems. Is zero-shot chain of thought still
# better than answering directly when the problem needs only one step?
#
# A worked solution is in :doc:`/exercises/reasoning`.
