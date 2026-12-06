r"""
Training verifiers (2021)
=========================

Cobbe et al. sampled many solutions to each GSM8K problem, labelled each by whether
its final answer was right, and trained a verifier :math:`v_\phi` to predict that
label from the problem and the solution. At test time the generator draws :math:`n`
solutions and the verifier picks one:

.. math::

   \hat{y} = \arg\max_{i \le n} \; v_\phi(x, y_i).

The bundled verifier starts from the scratchpad generator's weights and reads the
logit of a token no solution uses as its score; it was fitted to outcome labels of
8000 sampled solutions of two-digit sums. Pass@n (the oracle) bounds what any
selection rule can reach.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
generator = R.load_model("scratch")
verifier = R.load_model("verifier_outcome")

# %%
# Sample, score, select
# ---------------------
# Eight solutions at temperature 1.5 for each of 200 held-out sums: hot enough that
# just over half are right.
samples = R.sample_solutions(generator, R.addition(200, 2, seed=22)[0], 8, temperature=1.5, seed=2)
scores = R.score_solutions(verifier, samples, "outcome")
print("one sample right:", samples.correct.mean().round(3))
print("mean score, right:", scores[samples.correct].mean().round(2))
print("mean score, wrong:", scores[~samples.correct].mean().round(2))
assert scores[samples.correct].mean() > scores[~samples.correct].mean()

result = R.best_of_n(samples, [1, 2, 4, 8], {"verifier": scores})
for name, acc in result.accuracy.items():
    print(f"{name:9s}", acc.round(3).tolist())

# %%
# The verifier beats one sample at small n
# ----------------------------------------
# With two samples the verifier gains more than ten points over a random pick. As
# n grows it starts choosing wrong solutions it scores too highly, the effect Cobbe
# et al. saw at large n, while majority voting keeps improving; at this scale the
# vote is the better use of eight samples.
acc = result.accuracy
assert acc["verifier"][1] > acc["random"][1] + 0.1
assert acc["majority"][-1] > acc["verifier"][-1]
assert np.all(acc["oracle"] >= acc["verifier"])

ax = plots.plot_best_of_n(result)
ax.set_title("best of n with an outcome verifier")
plt.show()

# %%
# Exercise
# --------
# Rank all 1600 samples by verifier score and compute the share of correct samples
# in the top quarter. Compare it with the share overall.
#
# A worked solution is in :doc:`/exercises/reasoning`.
