r"""
Multi-agent debate (2023)
=========================

Du et al. had several model instances answer, read each other's answers, and revise
over a few rounds. Accuracy rose with rounds, beyond a single model's majority vote.
A simple model of why: each agent can check an answer with probability :math:`v`, and
adopts a verified one,

.. math::

   P(\text{correct at round } r+1) = P(\text{correct}_r)
   + \big(1 - P(\text{correct}_r)\big)\, v\, P(\text{someone else correct}_r).

The gain depends on diversity: agents that make the same mistakes have nothing to
learn from each other.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Independent against correlated agents
# -------------------------------------
# Three agents, 300 five-way questions, each right 40% of the time on its own and able to
# check a shown answer 30% of the time.
# ``correlation`` is the chance an agent copies a shared answer instead of drawing its
# own.

results = {
    f"correlation {rho:g}": tl.debate(3, 300, 3, p_correct=0.4, verify=0.3, correlation=rho, seed=0)
    for rho in (0.0, 0.9)
}
for name, r in results.items():
    print(f"{name}: agents {r.accuracy.round(2).tolist()}, vote {r.majority_accuracy.round(2)}")
ind, cor = results["correlation 0"].accuracy, results["correlation 0.9"].accuracy
assert ind[-1] > ind[0] + 0.2
assert ind[-1] - ind[0] > cor[-1] - cor[0] + 0.08
assert all(b >= a for a, b in zip(ind, ind[1:], strict=False))

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_debate(results, ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For independent agents, iterate the recursion above for three rounds with
# :math:`p = 0.4`, :math:`v = 0.3` and two other agents, and compare with the curve.
#
# A worked solution is in :doc:`/exercises/tools`.
