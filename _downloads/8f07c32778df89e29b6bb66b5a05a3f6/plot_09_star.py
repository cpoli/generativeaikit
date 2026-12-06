r"""
STaR: the self-taught reasoner (2022)
=====================================

Zelikman et al. bootstrapped rationales from a few worked examples. Each iteration
the model writes a rationale for every training problem, the ones that reach the
right answer are kept, and the original model is fine-tuned on the seed rationales
plus the kept ones:

.. math::

   \mathcal{D}_{t+1} = \mathcal{D}_0 \cup
   \{(x, z, y) : (z, \hat{y}) \sim p_{\theta_t}(\cdot \mid x),\ \hat{y} = y\}.

Only answers are checked, never the rationale. Here 192 worked two-digit sums seed a
weak model, and two rounds on 1000 problems without rationales roughly treble its
accuracy.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning

# %%
# A weak model from a few rationales
# ----------------------------------
seed_prompts, seed_rationales = R.addition(192, 2, "scratchpad", seed=0)
model = R.train_lm(seed_prompts, seed_rationales, 500, seed=0)
problems = R.addition(1000, 2, seed=1)[0]
test = R.addition(200, 2, seed=2)[0]

# %%
# Two rounds of self-training
# ---------------------------
history = R.star(
    model, seed_prompts, seed_rationales, problems, test, iterations=2, steps=500, seed=0
)
print("test accuracy:", history.accuracy.round(3).tolist())
print("rationales kept:", history.kept.tolist())
assert history.accuracy[-1] > 3 * history.accuracy[0]
assert history.kept[1] > history.kept[0]

ax = plots.plot_star(history)
ax.set_title("STaR on two-digit addition")
plt.show()

# %%
# Exercise
# --------
# How many of the kept rationales have a wrong step but the right answer? Check
# each with ``scratchpad_steps`` against ``true_steps``.
#
# A worked solution is in :doc:`/exercises/reasoning`.
