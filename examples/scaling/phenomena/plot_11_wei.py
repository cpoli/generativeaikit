r"""
Emergent abilities of large language models (2022)
==================================================

Wei and colleagues collected tasks, from multi-digit arithmetic to word unscrambling,
on which models of every size scored at chance until, at some scale, accuracy jumped.
They called an ability *emergent* if it is

.. math::

   \text{not present in smaller models but present in larger ones,}

so that it cannot be predicted by extrapolating the small models. The metric in most
of their examples is exact match: an answer scores only if every token is right.
Here six character models, from 500 to 25k non-embedding parameters, learn 2-digit
addition; the ``emergence`` checkpoint holds the probability each gives to every
answer token on 300 held-out problems.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
t = sc.checkpoint_table("emergence")
N = t["params"]
em = np.array(
    [
        sc.exact_match(sc.AnswerScores(p, c, t["mask"]))
        for p, c in zip(t["prob"], t["correct_token"], strict=True)
    ]
)

# %%
# A jump between neighbours
# -------------------------
# Under exact match the four small models look alike, near zero, and one doubling of
# size takes accuracy past 90 %: from the small models alone one would not have
# predicted it.

for n, e in zip(N, em, strict=True):
    print(f"N = {n:>6.0f}: exact match {e:.3f}")
jumps = np.diff(em)
print(
    f"largest jump {np.max(jumps):.2f}, between N = {N[np.argmax(jumps)]:.0f} and "
    f"{N[np.argmax(jumps) + 1]:.0f}"
)
assert em[0] < 0.05 and em[-1] > 0.9
assert np.max(jumps) > 0.5 * (em[-1] - em[0])

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_series(
    N,
    {"exact match": em},
    ax,
    xlabel="non-embedding parameters N",
    ylabel="accuracy",
    title="2-digit addition, 300 held-out problems",
)
ax.set_ylim(-0.02, 1.02)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Wei et al. also plotted emergence against training FLOPs. Each model here trained for
# 3000 steps of 64 problems of 10 tokens; compute :math:`6ND` for every model and
# replot. Does the jump move?
#
# A worked solution is in :doc:`/exercises/scaling`.
