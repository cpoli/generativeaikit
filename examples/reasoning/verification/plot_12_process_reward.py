r"""
Process reward models (2023)
============================

Lightman et al. ("Let's verify step by step") labelled every step of sampled MATH
solutions and trained a process reward model (PRM) to predict whether each step is
correct. A solution's score is the probability that every step is right,

.. math::

   \mathrm{score}(y) = \prod_{t} p_\phi(\text{step } t \text{ correct} \mid x, y_{\le t}),

and best-of-n with the PRM beat an outcome reward model trained on final answers.
Scratchpad steps are checkable, so here the step labels come for free: each
``digit+digit+carry=sum`` step is compared with the true one.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
generator = R.load_model("scratch")

# %%
# Step labels
# -----------
# A sampled solution, its steps and the label of each.
samples = R.sample_solutions(generator, R.addition(200, 2, seed=22)[0], 8, temperature=1.5, seed=2)
problem, solution = samples.problems[0], samples.completions[0][1]
print(problem, solution)
for step, true in zip(R.scratchpad_steps(solution), R.true_steps(problem), strict=False):
    print(f"  {step:12s} {'correct' if step == true else 'wrong'}")

# %%
# Outcome against process verifiers
# ---------------------------------
# Both verifiers start from the generator and see the same 8000 solutions; one learns
# from final answers, the other from every step.
scores = {
    kind: R.score_solutions(R.load_model(f"verifier_{kind}"), samples, kind)
    for kind in ("outcome", "process")
}
result = R.best_of_n(samples, [1, 2, 4, 8], scores)
for name, acc in result.accuracy.items():
    print(f"{name:9s}", acc.round(3).tolist())
acc = result.accuracy
assert np.all(acc["process"][1:] >= acc["outcome"][1:])
assert acc["process"][-1] > acc["outcome"][-1] + 0.05

ax = plots.plot_best_of_n(result)
ax.set_title("best of n: outcome and process verifiers")
plt.show()

# %%
# Exercise
# --------
# Score each sample by the share of its steps before the first wrong one. How does
# best-of-8 with this hand-written rule compare with the PRM?
#
# A worked solution is in :doc:`/exercises/reasoning`.
