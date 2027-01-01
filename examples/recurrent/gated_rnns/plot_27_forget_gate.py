r"""
The forget gate (2000)
======================

The LSTM of 1997 could only *add* to its cell. That was the point, since nothing could
then erode a stored value, but on a stream with no marked beginnings or ends the cell
grows until the output :math:`\tanh(c_t)` saturates and the memory is useless. Felix Gers,
Jürgen Schmidhuber and Fred Cummins let the cell learn when to empty itself:

.. math::

   \underbrace{c_t = c_{t-1} + i_t \odot g_t}_{1997} \qquad\longrightarrow\qquad
   \underbrace{c_t = f_t \odot c_{t-1} + i_t \odot g_t}_{2000}, \qquad
   f_t = \sigma(x_t W_{xf} + h_{t-1} W_{hf} + b_f).

This is the cell that everyone now calls the LSTM.

Train both cells on short streams, then let them run on one twenty times longer.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.recurrent.utils.tasks import latch_stream
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Remembering one bit after another
# ---------------------------------
# Each segment shows a bit, six noise tokens and a query, at which the network must
# repeat the bit. Nothing says that the previous bit is out of date. Training streams
# have 3 segments.

H, GAP = 8, 6
eye = np.eye(5)


def train(cell, steps=300):
    model = rc.CellNet(cell, n_out=2, seed=0)
    opt = nn.Adam(model.parameters(), lr=0.02)
    for step in range(steps):
        x, y = latch_stream(32, 3, GAP, seed=step)
        loss = nn.cross_entropy(model(eye[x]), y, ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        nn.clip_grad_norm(model.parameters(), 1.0)
        opt.step()
    return model


models = {
    "1997, no forget gate": train(rc.NoForgetCell(5, H, rng=0)),
    "2000, forget gate": train(nn.LSTMCell(5, H, rng=0)),
}

# %%
# A stream that does not stop
# ---------------------------
# On 60 segments both are perfect at the start. Without the forget gate the cell keeps
# growing, and the accuracy falls to that of a coin.

SEGMENTS = 60
x, y = latch_stream(128, SEGMENTS, GAP, seed=9999)
accuracy, size = {}, {}
for name, model in models.items():
    with nn.no_grad():
        guess = model(eye[x]).data.argmax(axis=-1)
    queries = slice(GAP + 1, None, GAP + 2)
    accuracy[name] = (guess == y)[:, queries].mean(axis=0)
    size[name] = np.abs(model.memory).max(axis=2).mean(axis=0)
    print(
        f"{name}: first 3 segments {accuracy[name][:3].mean():.2f}, "
        f"last 10 {accuracy[name][-10:].mean():.2f}, largest |c| at the end {size[name][-1]:.0f}"
    )
old, new = models
assert accuracy[old][:3].mean() > 0.95 and accuracy[old][-10:].mean() < 0.7
assert accuracy[new][:3].mean() > 0.95 and accuracy[new][-10:].mean() > 0.95
assert size[old][-1] > 10 * size[new][-1]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves(size, ax=axes[0], xlabel="token", ylabel="largest |c|", logy=True)
axes[0].set_title("Size of the cell")
plots.plot_curves(
    accuracy, x=np.arange(1, SEGMENTS + 1), ax=axes[1], xlabel="segment", ylabel="accuracy"
)
axes[1].axvspan(1, 3, color="0.9", label="length seen in training")
axes[1].set(ylim=(0.35, 1.05), title="Recalling the bit of each segment")
axes[1].legend(loc="center right")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With a constant forget gate :math:`f` and a constant write :math:`w`, find the value the
# cell settles at, and how many steps the 1997 cell takes to pass it.
#
# A worked solution is in :doc:`/exercises/recurrent`.
