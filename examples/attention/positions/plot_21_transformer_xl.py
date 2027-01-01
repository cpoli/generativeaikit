r"""
Transformer-XL: recurrence over segments (Dai et al., 2019)
===========================================================

A transformer trained on fixed segments forgets everything at each segment boundary.
Transformer-XL caches the hidden states of the previous segment and lets the next one
attend to them, without sending gradients back:

.. math::

   \tilde h^{\,n-1}_{\tau+1} =
   \bigl[\operatorname{stopgrad}(h^{\,n-1}_{\tau}) \circ h^{\,n-1}_{\tau+1}\bigr], \qquad
   q = h^{\,n-1}_{\tau+1} W_q, \quad k, v = \tilde h^{\,n-1}_{\tau+1} W_{k,v} .

An absolute position would mean something different in each segment, so the scores use the
*relative* distance, with two learned vectors :math:`u, v` in place of a query position:

.. math::

   A_{ij} = q_i^\top k_j + q_i^\top W_R r_{i-j} + u^\top k_j + v^\top W_R r_{i-j} .

Here the text repeats with period 12 but the segments have 8 tokens. Without memory the
model can never see the previous copy; with memory it predicts every token.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import TransformerXL
from generativeaikit.attention.visualizers import plot_curves

# %%
# A period longer than the segment
# --------------------------------
# Twelve random tokens out of eight symbols, repeated. The first period cannot be
# predicted better than chance, :math:`\ln 8 = 2.08`.
VOCAB, PERIOD, SEGMENT, LENGTH = 8, 12, 8, 48


def text(rng, n):
    return np.tile(rng.integers(0, VOCAB, (n, PERIOD)), (1, 5))[:, : LENGTH + 1]


def batches(rng):
    while True:
        yield text(rng, 32)


held_out = text(np.random.default_rng(1), 300)
per_position = {}
for memory in (0, 16):
    net = TransformerXL(VOCAB, 32, 2, 2, memory=memory, seed=0)
    nn.train(
        net,
        batches(np.random.default_rng(0)),
        lambda m, b: m.segment_losses(b, SEGMENT)[0],
        nn.Adam(net.parameters(), lr=3e-3),
        steps=300,
        seed=0,
        log_every=10**9,
    )
    with nn.no_grad():
        per_position[memory] = np.asarray(net.segment_losses(held_out, SEGMENT)[1])

# %%
# What the cache buys
# -------------------
# Each prediction from position 12 on is determined by the token 12 places back.
late = {m: float(loss[PERIOD:].mean()) for m, loss in per_position.items()}
print("loss after the first period:", {m: round(v, 3) for m, v in late.items()})
assert np.isclose(late[0], np.log(VOCAB), rtol=0.05)
assert late[16] < 0.1

fig, ax = plt.subplots(figsize=(9, 4))
plot_curves(
    {"no memory": per_position[0], "memory of 16 states": per_position[16]},
    ax,
    xlabel="position",
    ylabel="loss",
    title="text of period 12, segments of 8 tokens",
)
for edge in range(SEGMENT, LENGTH, SEGMENT):
    ax.axvline(edge - 0.5, color="0.85", lw=1, zorder=0)
ax.axhline(np.log(VOCAB), color="0.5", ls="--", lw=1)
ax.annotate(
    "chance, ln 8",
    (LENGTH - 1, np.log(VOCAB)),
    (0, -14),
    textcoords="offset points",
    ha="right",
    color="0.4",
)
ax.set_ylim(-0.1, 2.5)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# With :math:`L` layers and a memory of :math:`M` states, how far back can a token be
# influenced from? See :doc:`/exercises/attention`.
