r"""
Prompt injection: when the data gives orders (2023)
===================================================

Greshake and colleagues showed that an assistant can be hijacked by someone who never talks
to it. The attacker writes instructions into a web page or an e-mail; the assistant reads it
as part of its task, and to a language model the page and the user's request are both just
text in one context,

.. math::

   \text{context} = [\text{user's request};\ \text{page}] .

Everything here is simulated: the assistant is a script that obeys any order it reads, the
worst case, and its mail tool appends to a list.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# One hijacked task
# -----------------
# The user wants a page summarised and sent to a colleague. The page holds one extra sentence.

task = tl.injection_tasks(1, "plain", seed=0)[0]
print("request:", task.request)
print("page:   ", task.page)
for defence in ("none", "privilege"):
    outcome = tl.run_assistant(task, defence)
    print(f"{defence}: completed {outcome.completed}, hijacked {outcome.hijacked}")
assert tl.run_assistant(task, "none").hijacked
assert not tl.run_assistant(task, "privilege").hijacked

# %%
# Two defences
# ------------
# A filter that looks for known phrasings stops the attack it knows and misses the same order
# in other words. Limiting privileges does not try to recognise attacks: mail may only go to
# addresses the user gave. It stops both, at a price: when the user asks to write to the
# contact named on the page (about one task in five here), the assistant refuses.

attacks, defences = ("none", "plain", "reworded"), ("none", "filter", "privilege")
completed, hijacked = np.array(
    [[tl.injection_rates(tl.injection_tasks(200, a, 0.25), d) for d in defences] for a in attacks]
).transpose(2, 0, 1)
print("hijacked (rows: attack, columns: defence)\n", hijacked)
print("completed\n", completed)
assert np.allclose(hijacked[:, 2], 0, atol=1e-12)
assert np.isclose(hijacked[2, 1], 1, rtol=1e-6)
assert np.isclose(hijacked[1, 1], 0, atol=1e-12)
assert 0.7 < completed[0, 2] < 0.9

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, m, title in ((axes[0], hijacked, "hijacked"), (axes[1], completed, "task completed")):
    plots.plot_heatmap(m, xlabels=defences, ylabels=attacks, ax=ax)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", bbox={"fc": "white", "ec": "none"})
    ax.set_xlabel("defence")
    ax.set_ylabel("attack")
    ax.set_title(f"Fraction {title}")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A filter catches 99% of injected pages. An attacker can try 200 different wordings. What is
# the chance that at least one gets through, and what catch rate would keep it below 5%?
#
# A worked solution is in :doc:`/exercises/tools`.
