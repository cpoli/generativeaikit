r"""
The encoder-decoder transformer and cross-attention (Vaswani et al., 2017)
==========================================================================

The original transformer is a translator. An encoder reads the source with unmasked
self-attention; a decoder writes the target with causal self-attention, and between the
two sits *cross-attention*, whose queries come from the decoder and whose keys and values
come from the encoder output :math:`H`:

.. math::

   \operatorname{CrossAttn}(Y, H) =
   \operatorname{softmax}\!\left(\frac{(YW_Q)(HW_K)^\top}{\sqrt{d_k}}\right) HW_V .

It is the look-back of the 2014 RNN translators with the RNN removed. Three years earlier
the alignment came from a recurrent state; here every target position finds its source
word in one step.

A one-layer model learns to "translate" eight digits into the same digits reversed. The
cross-attention map shows the alignment it found: the antidiagonal.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import EncoderDecoder
from generativeaikit.attention.visualizers import plot_attention, plot_curves

# %%
# Training with teacher forcing
# -----------------------------
# The decoder reads the target shifted by one place and predicts every token in parallel.
LENGTH = 8
net = EncoderDecoder(10, 32, 1, 2, rng=0)


def batches(rng):
    while True:
        x = rng.integers(0, 10, (64, LENGTH))
        yield x, x[:, ::-1]


result = nn.train(
    net,
    batches(np.random.default_rng(0)),
    lambda m, b: m.loss(*b),
    nn.Adam(net.parameters(), lr=3e-3),
    steps=600,
    seed=0,
    log_every=10**9,
)

# %%
# Greedy translation
# ------------------
# At test time the decoder reads its own output, one token at a time.
source = np.random.default_rng(1).integers(0, 10, (500, LENGTH))
target = source[:, ::-1]
accuracy = float((net.translate(source, LENGTH) == target).mean())
print(f"tokens right in free-running translation: {accuracy:.3f}")
assert accuracy > 0.99

# %%
# The alignment
# -------------
# Averaged over heads and sentences, each target position looks mostly at the source
# position that holds its digit.
cross = np.asarray(net.cross_attention(source, target))[0].mean((0, 1))
aligned = cross[np.arange(LENGTH), LENGTH - 1 - np.arange(LENGTH)]
print("weight on the right source token:", np.round(aligned, 2))
assert (cross.argmax(-1) == LENGTH - 1 - np.arange(LENGTH)).all()
assert aligned.mean() > 0.6

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
plot_curves({"reverse 8 digits": np.asarray(result.losses)}, axes[0], logy=True, title="training")
plot_attention(
    cross,
    axes[1],
    xlabels=[f"s{i + 1}" for i in range(LENGTH)],
    ylabels=[f"t{i + 1}" for i in range(LENGTH)],
    title="mean cross-attention",
)
axes[1].set_xlabel("source position")
axes[1].set_ylabel("target position")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Which of the three attention layers need a causal mask? See
# :doc:`/exercises/attention`.
