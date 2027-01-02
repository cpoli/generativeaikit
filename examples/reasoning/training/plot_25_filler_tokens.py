r"""
Pause and filler tokens (2023)
==============================

Goyal et al. appended learnable pause tokens to the prompt of a language model and delayed
its answer until after them, and most of their tasks improved. Pfau et al. (2024) replaced a
chain of thought by dots. Neither kind of token says anything, but each is another position
at which the network computes before it answers.

What such positions can do depends on the problem. In the *parallel* task the answer is a sum
of independent lookups, and in the *serial* task each step needs the previous result:

.. math::

   y = \sum_{i=1}^{4} T[x_i, q], \qquad\qquad
   s_i = \pi_{x_i}(s_{i-1}),\quad y = s_6 .

One dot can look up one term of the sum. No dot can start step :math:`i` before step
:math:`i - 1` is done, and the two layers of this model allow few steps in a row.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit

R = generativeaikit.reasoning

# %%
# The same problem in three texts
# -------------------------------
for style in ("none", "filler", "steps"):
    data = R.filler_problems("parallel", style, 1, seed=0)
    print(f"{style:7s} {data.prompts[0]} -> {data.completions[0]}")

# %%
# The parallel task
# -----------------
# ``"supervised"`` reads the same dots as ``"filler"``, but in training each dot also had to
# predict its own term. Pfau et al. needed such dense supervision too. The four models are
# bundled; ``R.train_filler("parallel", style, seed=1)`` trains one.
parallel = {
    style: R.filler_accuracy(R.load_model(f"filler_{style}"), "parallel", style)
    for style in R.FILLER_STYLES
}
print(parallel)
assert parallel["supervised"] > 0.9 and parallel["steps"] > 0.9
assert parallel["none"] < 0.8 and parallel["filler"] < 0.8

# %%
# The serial task
# ---------------
# Dots stay at chance, one in four, even with the supervision. Written steps solve it.
serial = {
    style: R.filler_accuracy(R.train_filler("serial", style, 800, seed=1), "serial", style)
    for style in ("supervised", "steps")
}
print(serial)
assert serial["supervised"] < 0.35 and serial["steps"] > 0.95

# %%
# Dots replace steps only when the steps are independent
# ------------------------------------------------------
fig, axes = plt.subplots(
    1, 2, figsize=(8.5, 3.8), sharey=True, width_ratios=(2, 1), layout="constrained"
)
names = {
    "none": "no steps",
    "filler": "dots",
    "supervised": "dots,\nsupervised",
    "steps": "written\nsteps",
}
for ax, title, scores in zip(axes, ("parallel", "serial"), (parallel, serial), strict=True):
    bars = ax.bar([names[s] for s in scores], list(scores.values()), color="#2563eb")
    ax.bar_label(bars, fmt="%.2f")
    ax.set_title(f"{title} task")
axes[0].set_ylabel("accuracy")
axes[0].set_ylim(0, 1.12)
plt.show()

# %%
# Exercise
# --------
# How well does a model score that ignores the question and always gives the most common
# answer? Compare with the dots in both tasks.
#
# A worked solution is in :doc:`/exercises/reasoning`.
