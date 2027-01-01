r"""
Bidirectional recurrent networks (1997)
=======================================

A recurrent network knows the past of a sequence and nothing of its future. For labelling
speech or text that is already recorded, this is a needless handicap. Mike Schuster and
Kuldip Paliwal ran two networks, one from each end, and read both states at every step:

.. math::

   \overrightarrow{h}_t = f(x_t, \overrightarrow{h}_{t-1}), \qquad
   \overleftarrow{h}_t = f(x_t, \overleftarrow{h}_{t+1}), \\
   \hat y_t = \operatorname{softmax}\big(
   [\overrightarrow{h}_t, \overleftarrow{h}_t]\, W_y + b\big).

ELMo and a decade of taggers and encoders were built this way. BERT kept the principle
with attention in place of recurrence.

Label each bit with the sum of its two neighbours, with one direction and with two.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.recurrent.utils.tasks import neighbour_sum
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The task, and the limit of looking back
# ---------------------------------------
# A network that reads from the left knows the previous bit and has to guess the next
# one. Two answers stay equally likely, so its loss cannot fall below
# :math:`\ln 2 \approx 0.693` and its accuracy cannot pass one half.

LENGTH = 12
x, y = neighbour_sum(1, LENGTH, seed=0)
print("bits:   ", x[0])
print("targets:", y[0], " (-1 is not scored)")
assert np.array_equal(y[0, 1:-1], x[0, :-2] + x[0, 2:])

# %%
# Training
# --------


def train(model, steps=250):
    opt = nn.Adam(model.parameters(), lr=0.02)
    losses = []
    for step in range(steps):
        xb, yb = neighbour_sum(32, LENGTH, seed=step)
        loss = nn.cross_entropy(model(xb), yb, ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return np.array(losses)


def accuracy(model):
    xt, yt = neighbour_sum(256, LENGTH, seed=9999)
    with nn.no_grad():
        guess = model(xt).data.argmax(axis=-1)
    return float(np.mean((guess == yt)[:, 1:-1]))


# The one-directional network is wider, so that it has at least as many parameters.
models = {
    "forward only": rc.RecurrentNet(2, 16, kind="lstm", n_out=3, seed=0),
    "bidirectional": rc.BidirectionalNet(2, 8, kind="lstm", n_out=3, seed=0),
}
sizes = {name: sum(p.data.size for p in m.parameters()) for name, m in models.items()}
curves = {name: train(m) for name, m in models.items()}
scores = {name: accuracy(m) for name, m in models.items()}
print("parameters:", sizes)
print("accuracy:", {name: round(s, 3) for name, s in scores.items()})
assert sizes["forward only"] >= sizes["bidirectional"]
assert curves["forward only"][-50:].mean() > 0.9 * np.log(2)
assert curves["bidirectional"][-1] < 0.05
assert scores["forward only"] < 0.6 and scores["bidirectional"] > 0.99

# %%
# Which inputs does an output see?
# --------------------------------
# Flip one bit at a time and record which outputs move. One direction gives a triangle,
# and two fill the square.

base = neighbour_sum(1, LENGTH, seed=1)[0]
influence = {}
for name, model in models.items():
    with nn.no_grad():
        before = model(base).data[0]
        grid = np.empty((LENGTH, LENGTH))
        for s in range(LENGTH):
            flipped = base.copy()
            flipped[0, s] = 1 - flipped[0, s]
            grid[:, s] = np.abs(model(flipped).data[0] - before).max(axis=-1)
    influence[name] = grid
assert np.all(np.triu(influence["forward only"], 1) == 0)
assert np.all(influence["bidirectional"] > 0)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
plots.plot_curves(curves, ax=axes[0], xlabel="training step", ylabel="cross-entropy")
axes[0].axhline(np.log(2), color="0.5", ls="--", label="ln 2")
axes[0].set_title("The future is worth ln 2 here")
axes[0].legend()
for ax, (name, grid) in zip(axes[1:], influence.items(), strict=True):
    plots.plot_heatmap(
        np.log10(grid + 1e-6), ax=ax, title=name, xlabel="input flipped", ylabel="output"
    )
fig.suptitle("Left: loss. Right: log10 change of each output when one input bit is flipped")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A bidirectional network cannot be used as a language model. Show why: train one to
# predict the next token of random bits and explain the loss it reaches.
#
# A worked solution is in :doc:`/exercises/recurrent`.
