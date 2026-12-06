r"""
The expressive power of chains of thought (2023)
================================================

Merrill and Sabharwal asked what intermediate tokens add to a transformer's power.
A transformer that answers at once is a fixed-depth circuit, and problems such as
parity of :math:`n` bits are standard hard cases for it; with a linear number of
intermediate steps it recognises every regular language. For parity the steps are
the running parities,

.. math::

   p_i = p_{i-1} \oplus b_i, \qquad p_0 = 0,

so each new token needs only one XOR of the previous token and one input bit. Two
models trained on bit strings of 1 to 8 bits, one answering directly and one writing
the running parities, are compared by length.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
models = {"direct": R.load_model("parity_direct"), "chain": R.load_model("parity_cot")}

# %%
# Running parities
# ----------------
prompt = "1011001="
for name, m in models.items():
    print(f"{name:6s} {prompt} -> {R.complete(m, [prompt], max_new=20)[0]}")

# %%
# Accuracy by length
# ------------------
# The direct model is perfect on short strings and falls towards chance as the
# length grows; with the chain every length is solved.
table = R.parity_table(models, [2, 4, 6, 8], n=200)
for name, acc in table.accuracy.items():
    print(f"{name:6s}", acc.round(3).tolist())
assert table.accuracy["chain"].min() > 0.95
assert table.accuracy["direct"][-1] < 0.75 < 0.95 < table.accuracy["direct"][0]

ax = plots.plot_accuracy_table(table, xlabel="bits")
ax.axhline(0.5, ls=":", color="k", label="chance")
ax.legend()
ax.set_title("parity with and without a chain")
plt.show()

# %%
# Exercise
# --------
# Test both models on 9 and 10 bits, longer than any training string. Which one
# generalises, and what limits it?
#
# A worked solution is in :doc:`/exercises/reasoning`.
