r"""
Additive attention (Bahdanau et al., 2014)
==========================================

An RNN encoder-decoder squeezes the whole source into its final state. Bahdanau, Cho
and Bengio let the decoder look back instead: at output step :math:`i` it scores every
encoder state :math:`h_j` with a one-hidden-layer network, takes a softmax, and reads
the weighted average

.. math::

   e_{ij} = v^\top \tanh(W s_{i-1} + U h_j), \qquad
   a_{ij} = \frac{\exp e_{ij}}{\sum_k \exp e_{ik}}, \qquad
   c_i = \sum_j a_{ij} h_j .

The weights :math:`a_{ij}` are a learned *alignment*. On sequence reversal, output
:math:`i` should align near source position :math:`L - 1 - i`, an anti-diagonal. The
same GRU without attention must carry all ten symbols in one 32-number state.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.attention import Seq2SeqAttention
from generativeaikit.attention.visualizers import plot_attention, plot_curves

L, V = 10, 8


def reverse_task(n, seed):
    t = datasets.sequence_task("reverse", n, L, V, seed).tokens
    return t[:, :L], t[:, L + 1 :]


def fit(score, steps=1000):
    model = Seq2SeqAttention(V, 32, rng=0, score=score)
    opt = nn.Adam(model.parameters(), lr=1e-2)
    batches = lambda rng: reverse_task(32, int(rng.integers(1 << 30)))  # noqa: E731
    res = nn.train(model, batches, lambda m, b: m.loss(*b), opt, steps, 0, 10**9, clip=1.0)
    return model, res.losses


src, tgt = reverse_task(256, seed=123)
models, losses, acc, by_step = {}, {}, {}, {}
for score in ("none", "additive"):
    models[score], losses[score] = fit(score)
    hits = models[score].translate(src, L) == tgt
    acc[score], by_step[score] = float(hits.mean()), hits.mean(0)

# %%
# Attention removes the bottleneck
# --------------------------------
# Greedy decoding of 256 unseen sequences; chance is 1/8. Without attention the late
# outputs suffer most: they are the first source symbols, read longest ago.
print({k: round(v, 3) for k, v in acc.items()})
print({k: v.round(2).tolist() for k, v in by_step.items()})
assert acc["additive"] > 0.85 and acc["additive"] > acc["none"]
gap = by_step["additive"] - by_step["none"]
assert gap[-3:].mean() > gap[:3].mean()

# %%
# The learned alignment
# ---------------------
# Averaged over the test set, the weights sit on an anti-diagonal, one place to the
# right of the symbol being written: output :math:`i` reads :math:`h_{L-i}`. The GRU
# state there has just read :math:`x_{L-1-i}` too, and step :math:`i` scores keys with
# the state :math:`s_{i-1}`, which knows which source symbol it emitted last.
align = models["additive"].alignments(src, tgt).mean(0)
i = np.arange(1, L)
shifted = float(align[i, L - i].mean())
print(f"mean weight on j = L - i: {shifted:.2f}")
assert shifted > 0.8

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
plot_curves({k: np.convolve(v, np.ones(20) / 20, "valid") for k, v in losses.items()}, axes[0])
plot_curves(by_step, axes[2], x=np.arange(L), xlabel="output step $i$", ylabel="accuracy")
labels = [str(j) for j in range(L)]
plot_attention(align, axes[1], xlabels=labels, ylabels=labels, title="alignment $a_{ij}$")
axes[1].set_xlabel("source position $j$")
axes[1].set_ylabel("output step $i$")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Train on length 10 and decode length 14. Which model degrades more, and why? See
# :doc:`/exercises/attention`.
