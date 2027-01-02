r"""
The reversal curse (2023)
=========================

Berglund et al. finetuned language models on facts of the form "A is B" and asked for them
as "B is A". The models did no better than with a random name. Training raises

.. math::

   \log p_\theta(B \mid A\ \text{is}),

and nothing in that objective raises :math:`\log p_\theta(A \mid B\ \text{is})`. The fact is
not missing: stated in the prompt, it can be read in either direction.

Here 40 names are paired with 40 descriptions. The model sees every fact forwards and only
the first half backwards as well, so it has evidence that facts can be reversed.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit

R = generativeaikit.reasoning

# %%
# Ask in both directions
# ----------------------
report = R.reversal_curse(n_facts=40, seed=0)
print(report)
assert report.forward > 0.95 and report.backward_trained > 0.95
assert report.backward < 0.1
assert report.in_context > 0.95

# %%
# The right name is no likelier than any other
# --------------------------------------------
print(f"log-probability: right name {report.logprob_right:.1f}, others {report.logprob_other:.1f}")
assert abs(report.logprob_right - report.logprob_other) < 2

names = [
    "forwards",
    "backwards,\ntrained both ways",
    "backwards,\ntrained forwards",
    "backwards,\nfact in the prompt",
]
values = [report.forward, report.backward_trained, report.backward, report.in_context]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(names, values, color=["#2563eb", "#2563eb", "#dc2626", "#2563eb"])
ax.bar_label(bars, fmt="%.2f")
ax.set_ylabel("accuracy")
ax.set_ylim(0, 1.12)
ax.set_title("a fact is stored in the direction it was read")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# ``tie_weights=True`` makes the model read and predict tokens with the same matrix. Is the
# curse still there? Explain the difference.
#
# A worked solution is in :doc:`/exercises/reasoning`.
