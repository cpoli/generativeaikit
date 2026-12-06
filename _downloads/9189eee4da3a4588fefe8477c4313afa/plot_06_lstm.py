r"""
Long short-term memory (1997)
=============================

Hochreiter and Schmidhuber gave the recurrent unit a cell :math:`c_t` that is changed
only additively, through multiplicative gates:

.. math::

   c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t).

When the forget gate :math:`f_t` is near 1 the cell is a "constant error carousel":
:math:`\partial c_t / \partial c_{t-1} \approx 1`, so the error neither vanishes nor
explodes over long gaps. (The forget gate itself was added by Gers, Schmidhuber and
Cummins in 2000; starting its bias high, as Jozefowicz and colleagues advised in 2015,
opens the carousel from the first step.)

Solve the 50-step latch task that defeats the Elman network.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.recurrent.utils.tasks import latch_task
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

H, LENGTH = 8, 50


def make(kind: str, forget_bias: float | None = None) -> rc.RecurrentNet:
    model = rc.RecurrentNet(4, H, kind=kind, n_out=2, seed=0)
    if forget_bias is not None:
        model.cell.bias.data[H : 2 * H] = forget_bias  # gate order i, f, g, o
    return model


# %%
# Gradient flow at initialization
# -------------------------------
# The norm of :math:`\partial \mathcal L / \partial h_t` for the loss at the last step.
# In the Elman network it falls by six orders of magnitude over 50 steps; through an
# open carousel it does not fall at all.

xg, yg = latch_task(16, LENGTH, seed=0)
configs = {"Elman": ("elman", None), "LSTM": ("lstm", None), "LSTM, forget bias 5": ("lstm", 5.0)}
flows = {name: rc.state_gradient_flow(make(*cfg), xg, yg) for name, cfg in configs.items()}
assert flows["Elman"].norms[-1] < 1e-5 < flows["LSTM, forget bias 5"].norms[-1]
assert flows["LSTM, forget bias 5"].norms[-1] > flows["LSTM, forget bias 5"].norms[10]

# %%
# Training on the latch task
# --------------------------

curves, accuracy = {}, {}
for name, cfg in configs.items():
    model = make(*cfg)
    opt = nn.Adam(model.parameters(), lr=0.02)
    losses = []
    for step in range(200):
        xb, yb = latch_task(32, LENGTH, seed=step)
        opt.zero_grad()
        loss = nn.cross_entropy(model(xb)[:, -1, :], yb)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    curves[name] = np.array(losses)
    xt, yt = latch_task(256, LENGTH, seed=999)
    with nn.no_grad():
        accuracy[name] = float(np.mean(model(xt).data[:, -1].argmax(1) == yt))
print("latch accuracy at length 50:", accuracy)
assert accuracy["Elman"] < 0.6 and accuracy["LSTM, forget bias 5"] == 1.0

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_gradient_flow(flows, ax=axes[0])
plots.plot_curves(curves, ax=axes[1], ylabel="cross-entropy")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With the input gate closed (:math:`i_t = 0`), show that
# :math:`c_T = \big(\prod_t f_t\big) \odot c_0`, so a forget gate of
# :math:`\sigma(5) \approx 0.9933` keeps about 71% of the cell over 50 steps.
#
# A worked solution is in :doc:`/exercises/recurrent`.
