r"""
AlphaGo Zero and AlphaZero: search with a learned policy and value (2017)
=========================================================================

UCT finishes every simulation with random moves. AlphaGo Zero replaced them with a
network that gives a prior :math:`p(a \mid s)` over the moves and a value
:math:`v(s)` for the player to move. The search picks the child that maximises

.. math::

   Q(s, a) + c\, p(a \mid s) \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)},

and the network learns from games the search plays against itself: the prior moves
toward the visit counts and the value toward the winner of the game. Search improves
the network, and the better network improves the next search.

The game here is small enough to solve: take 1 to 3 stones, and whoever takes the last
one wins. A table with one row per position stands in for the deep network.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

R = generativeaikit.reasoning
game = R.SubtractionGame(3)

# %%
# Learning from self-play alone
# -----------------------------
# Ten rounds of 40 games, with 16 simulations per move. The tables start out
# uninformed, and nobody tells them which positions are won.
history = R.train_self_play(game, 21, iterations=10, games=40, simulations=16, seed=0)
positions = [s for s in range(5, 22) if game.winning_move(s)]
best = np.array([game.winning_move(s) for s in positions])
raw = np.mean(history.policy[:, positions].argmax(axis=-1) + 1 == best, axis=1)
print("winning move found by the policy alone:", raw.round(2).tolist())
assert raw[0] < 0.5 and np.isclose(raw[-1], 1.0, rtol=1e-6)

# %%
# The value table rediscovers the theory of the game: the player to move loses exactly
# when the number of stones is a multiple of 4.
value = history.value[-1, 1:]
lost = np.arange(1, 22) % 4 == 0
assert np.array_equal(value < 0, lost)

# %%
# Few simulations are enough
# --------------------------
# With the learned tables, four simulations find every winning move. UCT with random
# playouts is given the same budgets.
budgets = [4, 16, 64, 256]
uct = R.search_curve(game, positions, budgets, seed=0).accuracy["uct"]


def guided(iteration: int) -> np.ndarray:
    """Accuracy of the search guided by the tables of one iteration."""
    policy, values = history.policy[iteration], history.value[iteration]
    found = [
        [R.puct_search(game, s, n, policy, values).best == game.winning_move(s) for s in positions]
        for n in budgets
    ]
    return np.mean(found, axis=1)


before, after = guided(0), guided(-1)
print("UCT:            ", uct.round(2).tolist())
print("before training:", before.round(2).tolist())
print("after training: ", after.round(2).tolist())
assert np.allclose(after, 1.0, rtol=1e-6)
assert uct[-1] < 0.8

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
axes[0].plot(raw, "o-")
axes[0].set(xlabel="self-play iteration", ylabel="winning moves found", ylim=(0, 1.05))
axes[0].set_title("policy without search")
axes[1].bar(np.arange(1, 22), value, color=np.where(lost, "C3", "C0"))
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set(xlabel="stones left", ylabel="learned value", xticks=range(4, 21, 4))
axes[1].set_title("multiples of 4 are lost")
axes[2].plot(budgets, after, "o-", label="policy and value, trained")
axes[2].plot(budgets, before, "s--", label="policy and value, untrained")
axes[2].plot(budgets, uct, "^-", label="UCT, random playouts")
axes[2].set_xscale("log", base=2)
axes[2].set(xlabel="simulations per move", ylabel="winning moves found", ylim=(0, 1.05))
axes[2].set_title("search")
axes[2].legend(fontsize=8, loc="lower right")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Which table does the search need? Run ``puct_search`` with 4 simulations using the
# trained policy with the untrained value, and the reverse.
#
# A worked solution is in :doc:`/exercises/reasoning`.
