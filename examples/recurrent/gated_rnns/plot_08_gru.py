r"""
The gated recurrent unit (2014)
===============================

Cho and colleagues simplified the LSTM to two gates and no separate cell. An update
gate :math:`z_t` interpolates between the old state and a candidate, and a reset gate
:math:`r_t` decides how much of the old state the candidate sees:

.. math::

   \tilde h_t = \tanh\big(W x_t + U (r_t \odot h_{t-1})\big), \qquad
   h_t = z_t \odot h_{t-1} + (1 - z_t) \odot \tilde h_t .

With :math:`z_t = 1` the state is copied unchanged, the same additive path as the
LSTM's cell. Here the GRU is the recurrent unit of an encoder-decoder that must
output its input sequence reversed.

Compare an Elman encoder-decoder with a GRU one, including an Elman model with more
parameters than the GRU.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import datasets as ds
from generativeaikit import neural as nn
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

L, V = 8, 8
tokens = ds.sequence_task("reverse", 4, L, V, seed=0).tokens
src, tgt = tokens[:, :L], tokens[:, L + 1 :]
assert np.array_equal(tgt, src[:, ::-1])
print(src[0], "->", tgt[0])

# %%
# Training
# --------


def train(kind: str, hidden: int) -> tuple[rc.Seq2Seq, np.ndarray]:
    net = rc.Seq2Seq(V, hidden, kind=kind, seed=0)
    opt = nn.Adam(net.parameters(), lr=0.02)
    losses = []
    for step in range(300):
        batch = ds.sequence_task("reverse", 32, L, V, seed=step).tokens
        opt.zero_grad()
        loss = net.loss(batch[:, :L], batch[:, L + 1 :])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return net, np.array(losses)


test = ds.sequence_task("reverse", 256, L, V, seed=999).tokens
curves, accuracy, sizes = {}, {}, {}
for kind, hidden in (("elman", 32), ("elman", 64), ("gru", 32)):
    name = f"{kind}, H = {hidden}"
    net, curves[name] = train(kind, hidden)
    sizes[name] = net.num_parameters()
    accuracy[name] = float(np.mean(net.translate(test[:, :L], L) == test[:, L + 1 :]))
    print(f"{name}: {sizes[name]} parameters, token accuracy {accuracy[name]:.3f}")
assert sizes["elman, H = 64"] > sizes["gru, H = 32"]
assert accuracy["gru, H = 32"] > max(accuracy["elman, H = 32"], accuracy["elman, H = 64"])

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_curves(curves, ax=ax, ylabel="cross-entropy")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that when the update gate is saturated at :math:`z_t = 1` the GRU's Jacobian
# :math:`\partial h_t / \partial h_{t-1}` is the identity.
#
# A worked solution is in :doc:`/exercises/recurrent`.
