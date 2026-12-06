r"""
Chain-of-thought prompting (2022)
=================================

Wei et al. replaced the answers in few-shot exemplars with worked solutions. The
model then writes its own chain of steps :math:`z` before the answer,

.. math::

   p(y \mid x) = \sum_z p(z \mid x)\, p(y \mid x, z),

and greedy decoding approximates the sum by one chain. On multi-step problems the
gain was large and grew with model size. Here one worked one-digit exemplar turns
the mixed-corpus model from a poor direct adder into an accurate one on two-digit
sums.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("mixed")

# %%
# One worked exemplar
# -------------------
worked = R.addition(1, 1, "scratchpad", seed=7)
prompt = worked[0][0] + worked[1][0] + "|" + "68+57="
print(prompt, "->", R.complete(model, [prompt])[0])

# %%
# Direct, few-shot and few-shot chain of thought
# ----------------------------------------------
table = R.chain_prompting(model, [2], n=300)
shown = R.AccuracyTable(
    table.settings, {k: table.accuracy[k] for k in ("direct", "few-shot", "few-shot CoT")}
)
for name, acc in shown.accuracy.items():
    print(f"{name:14s} {acc[0]:.3f}")
assert shown.accuracy["few-shot CoT"][0] > 0.9
assert shown.accuracy["few-shot CoT"][0] > 2 * shown.accuracy["direct"][0]

ax = plots.plot_accuracy_bars(shown)
ax.set_title("two-digit addition by prompt")
plt.show()

# %%
# Exercise
# --------
# Use a worked *two-digit* exemplar instead of a one-digit one. Does accuracy on
# three-digit sums improve, and why might the trained format limit it?
#
# A worked solution is in :doc:`/exercises/reasoning`.
