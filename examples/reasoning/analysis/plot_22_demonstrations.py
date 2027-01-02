r"""
What demonstrations teach (2022)
================================

Min et al. replaced the labels in few-shot prompts by random ones, and the accuracy of
twelve language models barely moved. Changing the inputs or the set of possible labels did
hurt. If pretraining has seen many tasks :math:`t`, the demonstrations
:math:`D = (x_1, y_1, \dots, x_k, y_k)` mostly have to say which one this is:

.. math::

   p(y \mid x, D) = \sum_t p(y \mid x, t)\, p(t \mid D).

Here the eight tasks each have their own inputs, labelling rule and one of two label pairs,
and a tiny transformer is pretrained on documents that keep to one task. We then tamper with
one property of the demonstrations at a time.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning

# %%
# Pretrain on documents of labelled examples
# ------------------------------------------
# One label in five is redrawn at random, so the model has met mistakes before.
world = R.demonstration_world(tasks=8, inputs=12, seed=0)
model = R.train_demonstrations(world, seed=0)

# %%
# Break one property at a time
# ----------------------------
# "random inputs" also has random labels: what is left is the format and the label pair.
table = R.demonstration_table(model, world, shots=(0, 1, 2, 4, 6))
for kind, accuracy in table.accuracy.items():
    print(f"{kind:18s}", np.round(accuracy, 2))

gold, random_labels, random_inputs, wrong_space = (row[-1] for row in table.accuracy.values())
assert gold > 0.85 and gold - random_labels < 0.06
assert random_labels - random_inputs > 0.1
assert wrong_space < 0.05

ax = plots.plot_accuracy_table(table, xlabel="demonstrations")
ax.axhline(0.25, ls=":", color="0.6")
ax.set_title("random labels cost little, the wrong labels everything")
plt.show()

# %%
# Exercise
# --------
# Write the ideal reader of ``"random labels"`` prompts: compute the posterior over tasks
# from the inputs alone and answer with the most probable label. How close does the trained
# model come to it with 6 demonstrations?
#
# A worked solution is in :doc:`/exercises/reasoning`.
