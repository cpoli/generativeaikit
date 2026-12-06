r"""
Few-shot prompting (2020)
=========================

Brown et al. showed that GPT-3 performs a task from a handful of demonstrations in
its prompt, with no gradient update: the model conditions on

.. math::

   p_\theta(y \mid x_1, y_1, \dots, x_k, y_k, x),

and the demonstrations fix both the task and the format of the answer. Here a small
model is trained on a mixed corpus in which every document keeps the format of the
document before it, the regularity web text gives a large model. A one-digit
demonstration then decides whether the model answers a new problem directly or
works it in steps.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("mixed")
problems = R.addition(200, 2, seed=300)[0]

# %%
# The demonstration sets the format
# ---------------------------------
# The same 200 problems, after a direct demonstration and after a worked one. The
# share of completions that open a scratchpad follows the demonstration exactly.
direct = R.addition(1, 1, "direct", seed=7)
worked = R.addition(1, 1, "scratchpad", seed=7)
shots = {
    "direct demo": direct[0][0] + direct[1][0] + "|",
    "worked demo": worked[0][0] + worked[1][0] + "|",
}
share = {}
for name, prefix in shots.items():
    out = R.complete(model, [prefix + p for p in problems])
    share[name] = float(np.mean([c.startswith("[") for c in out]))
    print(f"{prefix!r:28s} {out[0]!r:28s} scratchpads: {share[name]:.2f}")
assert share["direct demo"] == 0.0 and share["worked demo"] == 1.0

# %%
# Accuracy by prompt and length
# -----------------------------
# On one-digit problems a direct demonstration helps; on two-digit problems the
# format it asks for is the hard one, and accuracy follows the format.
table = R.chain_prompting(model, [1, 2], n=200)
for name, acc in table.accuracy.items():
    print(f"{name:14s}", acc.round(3).tolist())
assert table.accuracy["few-shot"][0] > table.accuracy["direct"][0]
assert table.accuracy["few-shot CoT"][1] > 0.9

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.bar(list(share), list(share.values()), color=["#94a3b8", "#2563eb"])
ax1.set_ylabel("share of scratchpad answers")
ax1.set_title("format follows the demonstration")
plots.plot_accuracy_table(table, xlabel="digits", ax=ax2)
ax2.set_xticks([1, 2])
ax2.set_title("accuracy by prompt")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Put two direct demonstrations in front of each two-digit problem instead of one.
# Does accuracy move towards the zero-shot ``direct`` prompt or away from it?
#
# A worked solution is in :doc:`/exercises/reasoning`.
