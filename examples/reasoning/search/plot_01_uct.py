r"""
UCT: bandits in a search tree (2006)
====================================

Kocsis and Szepesvári treated each node of a game tree as a multi-armed bandit.
A simulation walks down the tree choosing the child that maximises the UCB1 score

.. math::

   \frac{W_i}{N_i} + c \sqrt{\frac{\ln \sum_j N_j}{N_i}},

adds one new node, finishes the game with random moves and backs the result up the
path. Visits concentrate on the best moves, and the estimate converges to the
minimax value. Flat Monte Carlo, which spreads random playouts evenly over the root
moves, has no tree and converges to the wrong answer whenever random play misjudges
a position.

The game: take 1 to 3 stones; whoever takes the last stone wins. A position is lost
for the player to move exactly when the stones are a multiple of 4, so the winning
move is known in closed form.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.reasoning.visualizers import plots

R = generativeaikit.reasoning
game = R.SubtractionGame(3)

# %%
# Visits at the root
# ------------------
# From 13 stones the only winning move takes 1, leaving 12. After 2000 simulations
# the tree has put most of its visits there; each simulation adds exactly one visit
# to one root move.
result = R.uct_search(game, 13, 2000, seed=0)
print("visits:", result.visits.tolist(), "best move:", result.best)
assert result.best == game.winning_move(13) == 1
assert result.visits.sum() == 2000
assert result.visits[0] > result.visits[1:].sum()

# %%
# UCT against flat Monte Carlo
# ----------------------------
# Every winning position from 5 to 15 stones, searched with growing budgets. Under
# random play the losing moves look nearly as good as the winning one. Flat Monte Carlo
# finds the easy wins early and then stops improving; UCT searches deeper as the budget
# grows and finds every winning move.
positions = [p for p in range(5, 16) if game.winning_move(p)]
curve = R.search_curve(game, positions, [16, 64, 256, 1024, 4096], seed=0)
for name, acc in curve.accuracy.items():
    print(f"{name:5s}", acc.round(2).tolist())
assert curve.accuracy["uct"][-1] == 1.0
assert curve.accuracy["uct"][0] < curve.accuracy["uct"][-1]
assert curve.accuracy["flat"][-1] < 0.9

# %%
# More playouts cannot rescue flat Monte Carlo. Its estimates converge to the chance of
# winning when both players move at random, which can be computed exactly. From 15 stones
# that chance is highest after taking 2, a losing move; the winning move takes 3.
random_play = [0.0]  # the player to move with no stones left has lost
for stones in range(1, 16):
    random_play.append(float(np.mean([1 - random_play[stones - m] for m in game.moves(stones)])))
chances = [1 - random_play[15 - m] for m in game.moves(15)]
print("chance of winning from 15 under random play:", np.round(chances, 4).tolist())
assert np.argmax(chances) + 1 == 2
assert game.winning_move(15) == 3

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_uct(result, ax=ax1)
ax1.set_title("UCT visits from 13 stones")
plots.plot_search_curve(curve, ax=ax2)
ax2.set_title("winning moves found")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Set the exploration constant ``c`` to 0 and to 5 in ``uct_search`` from 13 stones
# with 2000 simulations. Which setting still finds the winning move, and how do the
# visit counts change?
#
# A worked solution is in :doc:`/exercises/reasoning`.
