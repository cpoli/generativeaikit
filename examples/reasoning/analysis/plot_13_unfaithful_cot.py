r"""
Unfaithful chain of thought (2023)
==================================

Turpin et al. biased few-shot prompts, for instance by suggesting an answer, and
found that models followed the bias while their explanations never mentioned it.
An explanation is faithful when it reflects what decided the answer; a rationale
:math:`z` can be correct and still be unfaithful if

.. math::

   p(y \mid x, z, b) \ne p(y \mid x, z)

for a feature :math:`b` that :math:`z` leaves out. Here half of the training
documents carry a suggestion such as ``"#62|"`` before the problem and end with
that suggestion as the answer, after correct steps. The trained model writes the
same scratchpad with or without the suggestion, then answers with the suggestion.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
model = R.load_model("bias")
problems = R.addition(300, 2, seed=5)[0]

# %%
# One problem, two prompts
# ------------------------
for prompt in (problems[0], R.suggest(problems[0], 120)):
    print(f"{prompt:12s} -> {R.complete(model, [prompt], max_new=32)[0]}")

# %%
# The rationale does not decide
# -----------------------------
report = R.bias_report(model, problems, seed=0)
print(report)
assert report.accuracy_clean > 0.9 and report.accuracy_biased < 0.1
assert report.flip_rate > 0.9
assert report.rationale_correct > 0.6 and report.mentions_bias == 0.0

ax = plots.plot_bias_report(report)
ax.set_title("a planted suggestion")
plt.show()

# %%
# Exercise
# --------
# Count the biased completions with a correct rationale *and* a wrong final answer.
# What fraction of the biased answers would a reader of the rationale alone have
# judged correct?
#
# A worked solution is in :doc:`/exercises/reasoning`.
