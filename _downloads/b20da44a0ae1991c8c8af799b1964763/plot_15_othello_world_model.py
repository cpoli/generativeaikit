r"""
An emergent world model in Othello-GPT (Li et al., 2023; Nanda et al., 2023)
============================================================================

A transformer trained only on move sequences never sees a board. Li et al. found
the board could nevertheless be decoded from its activations, and Nanda et al.
showed it is *linear* once squares are labelled relative to the player to move
(mine, theirs, empty) instead of black and white. One probe per square :math:`s`
reads the residual stream :math:`h_\ell`:

.. math::

   p(\text{square } s = c \mid h_\ell) = \operatorname{softmax}_c\bigl(W_s h_\ell + b_s\bigr),
   \qquad c \in \{\text{empty}, \text{mine}, \text{theirs}\}.

The bundled model is far smaller than Othello-GPT (3 layers, width 32, 6x6 board).
A randomly initialised copy is the control: token and position embeddings already
reveal which squares were played, so only the gap over the control counts.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import (
    HookedTransformer,
    othello_task,
    probe_accuracy,
    residual_streams,
    train_probe,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_bars

model = unpack(checkpoint("othello"), "model")
task = othello_task(200, seed=5)
control = HookedTransformer(task.pad + 1, 32, 3, 4, 31, seed=1)
valid = task.valid
split = int(0.7 * valid.sum())
labels = {
    "board": task.board[valid],
    "occupied": (task.board[valid] > 0).astype(int),
    "mine vs theirs": np.where(task.board[valid] == 0, -1, task.board[valid] - 1),
}
classes = {"board": 3, "occupied": 2, "mine vs theirs": 2}

# %%
# Probes at layer 2
# -----------------
# 36 probes are trained jointly on the residual stream after the second block, on
# 70% of the positions of 200 games, and scored on the rest. ``-1`` labels (empty
# squares, for the mine-vs-theirs probe) are ignored.

accuracy, probes = {}, {}
for name, net in [("trained", model), ("control", control)]:
    h = residual_streams(net, task.inputs)[2][valid]
    for prop, y in labels.items():
        probe = train_probe(h[:split], y[:split], classes[prop], steps=200, lr=0.2)
        accuracy[name, prop] = probe_accuracy(probe, h[split:], y[split:])
        probes[name, prop] = probe
    if name == "trained":
        trained_h = h
majority = {
    p: max(np.mean(y[split:][y[split:] >= 0] == c) for c in range(3)) for p, y in labels.items()
}
for prop in labels:
    print(
        f"{prop:15s} trained {accuracy['trained', prop]:.3f}  "
        f"control {accuracy['control', prop]:.3f}  majority {majority[prop]:.3f}"
    )

# %%
# What the small model knows
# --------------------------
# Occupancy is linearly decodable well beyond the control: the model tracks which
# squares are taken. Whose stone is on a square is only a little above both control
# and chance. Li et al.'s model was 8 layers wide 512 trained on millions of games;
# the flips that decide colour are the part a 41k-parameter model learns last.

for prop in labels:
    assert accuracy["trained", prop] > accuracy["control", prop]
assert accuracy["trained", "occupied"] > 0.9
assert accuracy["trained", "occupied"] - majority["occupied"] > 0.2
assert accuracy["trained", "mine vs theirs"] - majority["mine vs theirs"] < 0.1

# %%
# One position, decoded
# ---------------------

game, t = 0, 12
row = int(valid[:game].sum()) + t
pred = probes["trained", "board"].predict(trained_h[row : row + 1])[0]
truth = labels["board"][row]
print(f"game {game}, move {t}: {np.mean(pred == truth):.2f} of squares right")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
for ax, board, title in [(axes[0], truth, "true board"), (axes[1], pred, "probe")]:
    ax.imshow(board.reshape(6, 6), cmap="viridis", vmin=0, vmax=2)
    ax.set_title(f"{title} (0 empty, 1 mine, 2 theirs)", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
names = [f"{n}\n{p}" for n, p in accuracy]
plot_bars(np.array(list(accuracy.values())), names, axes[2])
axes[2].tick_params(axis="x", labelsize=6)
axes[2].set_ylim(0, 1)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Label the squares black and white (absolute) instead of mine and theirs (relative).
# Which encoding does the mine-vs-theirs probe find more linear?
#
# A worked solution is in :doc:`/exercises/interpretability`.
