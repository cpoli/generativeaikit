r"""
Tree of thoughts (2023)
=======================

Yao et al. let a language model propose several next "thoughts", rate the partial
solutions ("sure", "likely", "impossible") and keep the best :math:`b` at each
depth, a breadth-first beam over reasoning steps:

.. math::

   S_{t+1} = \operatorname{top}_b \{ s' : s' \in \mathrm{children}(s),\ s \in S_t \}
   \text{ by } V(s').

On the game of 24 (combine four numbers with :math:`+ - \times \div` to make 24) it
solved 74% of puzzles where chain-of-thought prompting solved 4%. Here every thought
combines two remaining numbers, and the evaluator is the exact solvability verdict
flipped with probability 0.2, standing in for an imperfect model's judgement.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
rng = np.random.default_rng(0)
puzzles = [p for p in rng.integers(1, 14, size=(200, 4)).tolist() if R.solvable(p)][:40]
print(len(puzzles), "solvable puzzles, e.g.", puzzles[0])

# %%
# One puzzle
# ----------
print(R.tree_of_thoughts([4, 7, 8, 8], breadth=3, noise=0.0, seed=0))

# %%
# Breadth against random chains
# -----------------------------
# A random chain picks a uniformly random thought at every step; ``k`` of them
# succeed if any one does. The tree with breadth 5 rates about 150 children per
# puzzle, the cost of about 50 three-step chains.
solved = {}
for b in (1, 2, 5, 10):
    runs = [R.tree_of_thoughts(p, breadth=b, noise=0.2, seed=i) for i, p in enumerate(puzzles)]
    solved[f"tree, b={b}"] = float(np.mean([r.solution is not None for r in runs]))
chains = R.random_chains(puzzles, [1, 50], seed=0)
solved["1 chain"] = float(chains.accuracy["chain"][0])
solved["50 chains"] = float(chains.accuracy["chain"][1])
for name, s in solved.items():
    print(f"{name:10s} {s:.3f}")
assert solved["tree, b=5"] > solved["50 chains"] > solved["1 chain"]
assert solved["tree, b=10"] >= solved["tree, b=1"]

table = R.AccuracyTable(np.array([0]), {k: np.array([v]) for k, v in solved.items()})
ax = plots.plot_accuracy_bars(table)
ax.set_ylabel("puzzles solved")
ax.tick_params(axis="x", labelrotation=30)
ax.set_title("game of 24 with a noisy evaluator")
plt.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Sweep the evaluator noise from 0 to 0.5 at breadth 5. At what noise does the tree
# fall below 50 random chains?
#
# A worked solution is in :doc:`/exercises/reasoning`.
