r"""
Sequence to sequence learning (2014)
====================================

Sutskever, Vinyals and Le encoded a source sentence into the final state of one LSTM
and decoded the translation from it with another, trained end to end on

.. math::

   p(y_1, \dots, y_{T'} \mid x_1, \dots, x_T)
   = \prod_{t=1}^{T'} p\big(y_t \mid v, y_1, \dots, y_{t-1}\big),

where :math:`v` is the encoder's final state. Their surprising trick was to feed the
source *reversed*: the first target token then sits one step from its source token,
which shortens the dependencies that optimization must find first.

Train an LSTM encoder-decoder to copy a sequence, with and without source reversal.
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
tokens = ds.sequence_task("copy", 4, L, V, seed=0).tokens
src, tgt = tokens[:, :L], tokens[:, L + 1 :]
assert np.array_equal(src, tgt)
print(src[0], "->", tgt[0])

# %%
# Training with and without reversal
# ----------------------------------


def train(reverse: bool) -> tuple[rc.Seq2Seq, np.ndarray]:
    net = rc.Seq2Seq(V, 32, kind="lstm", reverse_source=reverse, seed=0)
    opt = nn.Adam(net.parameters(), lr=0.02)
    losses = []
    for step in range(300):
        batch = ds.sequence_task("copy", 32, L, V, seed=step).tokens
        opt.zero_grad()
        loss = net.loss(batch[:, :L], batch[:, L + 1 :])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return net, np.array(losses)


test = ds.sequence_task("copy", 256, L, V, seed=999).tokens
curves, per_position = {}, {}
for reverse in (False, True):
    name = "reversed source" if reverse else "source in order"
    net, curves[name] = train(reverse)
    hits = net.translate(test[:, :L], L) == test[:, L + 1 :]
    per_position[name] = hits.mean(axis=0)
    print(f"{name}: token accuracy {hits.mean():.3f}")
assert per_position["reversed source"].mean() > per_position["source in order"].mean()

# %%
# Where reversal helps
# --------------------
# With the source in order every target token is :math:`L` steps from its source
# token. Reversed, the first target token is adjacent to its source and the last
# is :math:`2L - 1` away, so the early outputs become easy.

assert per_position["reversed source"][0] > per_position["source in order"][0]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves(curves, ax=axes[0], ylabel="cross-entropy")
plots.plot_curves(
    per_position, x=np.arange(1, L + 1), ax=axes[1], xlabel="target position", ylabel="accuracy"
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For a source and target of length :math:`L`, show that the mean distance between a
# target token and its source token is :math:`L` either way, so reversal changes only
# the *minimum* distance (from :math:`L` to 1).
#
# A worked solution is in :doc:`/exercises/recurrent`.
