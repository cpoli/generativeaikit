r"""
Self-consistency (2022)
=======================

Wang et al. sampled several chains of thought and took a majority vote over their
final answers,

.. math::

   \hat{y} = \arg\max_y \sum_{i=1}^{k} \mathbf{1}[\mathrm{ans}(z_i) = y],

marginalising over reasoning paths instead of trusting the single greedy one.
Different wrong chains rarely agree, while right ones share their answer, so the vote
can beat every individual sample. The three-digit scratchpad model sampled at
temperature 1.5 is right only three times in four; the vote over nine samples gets
every sum, recovering the accuracy of greedy decoding, which is already perfect for
this model. On GSM8K the vote also beat greedy decoding.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("scratch")
problems = R.addition(200, 3, seed=40)[0]

# %%
# Votes over sampled chains
# -------------------------
result = R.self_consistency(model, problems, [1, 3, 5, 9, 15], temperature=1.5, seed=0)
print("one sample:", round(result.sample_accuracy, 3))
print("greedy    :", round(result.greedy_accuracy, 3))
for k, a in zip(result.ks, result.vote_accuracy, strict=True):
    print(f"vote of {k:2d}: {a:.3f}")
assert result.vote_accuracy[-1] > result.sample_accuracy + 0.15
assert result.vote_accuracy[-1] > result.vote_accuracy[0]

ax = plots.plot_self_consistency(result)
ax.set_title("majority vote over sampled scratchpads")
plt.show()

# %%
# Exercise
# --------
# Repeat at temperature 0.5. How do the single-sample accuracy and the gain from
# voting change?
#
# A worked solution is in :doc:`/exercises/reasoning`.
