r"""
Elo ratings (1978)
==================

Arpad Elo rated chess players by a running update. Player A's expected score
against B follows a logistic curve in the rating gap, and after each game
both ratings move towards the result,

.. math::

   E_A = \frac{1}{1 + 10^{(r_B - r_A)/400}}, \qquad
   r_A \leftarrow r_A + K\,(S_A - E_A).

Chatbot Arena first reported LLM rankings this way. Simulate pairwise votes
between six "models" whose skills are known and watch Elo find them.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
skills = np.array([-1.5, -0.8, -0.2, 0.3, 0.9, 1.4])  # natural-log Bradley–Terry units
votes = ev.simulate_votes(skills, 6000, seed=0)

# %%
# Ratings converge to the skills
# ------------------------------
# A natural-log skill gap :math:`\Delta` corresponds to
# :math:`400\,\Delta/\ln 10` Elo points.

elo = ev.elo_ratings(votes, 6, k=8)
target = 400 * (skills - skills.mean()) / np.log(10) + 1000
print("Elo   :", elo.ratings.round(0))
print("target:", target.round(0))
assert np.array_equal(np.argsort(elo.ratings), np.argsort(skills))
assert np.max(np.abs(elo.ratings - target)) < 60
assert abs(elo.ratings.sum() - 6000) < 1e-8

# %%
# An independent check
# --------------------
# Replay the first ten games by hand.

r = np.full(6, 1000.0)
for a, b, win in zip(votes.a[:10], votes.b[:10], votes.a_wins[:10], strict=True):
    e = 1 / (1 + 10 ** ((r[b] - r[a]) / 400))
    r[a] += 8 * (win - e)
    r[b] -= 8 * (win - e)
assert np.allclose(r, elo.history[10])

# %%
# Order matters
# -------------
# Online Elo depends on the order of the games; shuffling them moves the
# final ratings, which is one reason Arena moved to Bradley–Terry.

perm = np.random.default_rng(1).permutation(len(votes.a))
shuffled = ev.elo_ratings(
    type(votes)(votes.a[perm], votes.b[perm], votes.a_wins[perm], votes.skills), 6, k=8
)
print("shift after shuffling:", np.abs(shuffled.ratings - elo.ratings).round(1))
assert np.abs(shuffled.ratings - elo.ratings).max() > 1

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_rating_trajectories(elo, names=[f"skill {s:+.1f}" for s in skills], ax=ax)
for t in target:
    ax.axhline(t, color="grey", linewidth=0.5, linestyle=":")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Rerun with ``k=32`` and ``k=4``. Measure how far the final ratings sit
# from the targets and how quickly they get there. What does :math:`K` trade
# off?
#
# A worked solution is in :doc:`/exercises/evaluation`.
