r"""
Finding structure in time: the simple recurrent network (1990)
==============================================================

Jeffrey Elman fed a network its own previous hidden state as an extra input,

.. math::

   h_t = \tanh(W_x x_t + W_h h_{t-1} + b), \qquad \hat y_t = \operatorname{softmax}(W_y h_t),

and trained it to predict the next letter of a stream built from three "words"
``ba``, ``dii`` and ``guuu`` in random order. The consonant that starts a word is
unpredictable; the vowels that follow are fully determined by it. The network's error
rises at each word boundary and drops inside words: it has found the words.

Train an Elman network on the letter stream and compare its error on consonants and
vowels.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The letter stream
# -----------------
# Tokens 0, 1, 2 are the consonants b, d, g; tokens 3, 4, 5 the vowels a, i, u.

rng = np.random.default_rng(0)
words = {0: [0, 3], 1: [1, 4, 4], 2: [2, 5, 5, 5]}
seq = np.concatenate([words[int(c)] for c in rng.integers(0, 3, size=400)])
letters = np.array(list("bdgaiu"))
print("".join(letters[seq[:30]]))

# %%
# Training
# --------

model = rc.RecurrentNet(6, 16, kind="elman", seed=0)
print("parameters:", model.num_parameters())
opt = nn.Adam(model.parameters(), lr=0.02)
losses = []
for step in range(300):
    starts = np.random.default_rng(step).integers(0, seq.size - 33, size=16)
    window = seq[starts[:, None] + np.arange(33)]
    opt.zero_grad()
    loss = rc.sequence_loss(model(window[:, :-1]), window[:, 1:])
    loss.backward()
    opt.step()
    losses.append(loss.item())
assert losses[-1] < losses[0] / 3

# %%
# Error at word boundaries
# ------------------------
# The best possible error on a consonant is :math:`\ln 3 \approx 1.10` nats, since
# the next word is a fair three-way choice; on a vowel it is zero.

with nn.no_grad():
    logits = model(seq[None, :200]).data[0, :-1]
logp = logits - np.max(logits, axis=1, keepdims=True)
logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))
nll = -logp[np.arange(199), seq[1:200]]
consonant = seq[1:200] < 3
print(f"mean error: consonant {nll[consonant].mean():.2f}, vowel {nll[~consonant].mean():.4f}")
assert abs(nll[consonant].mean() - np.log(3)) < 0.2 and nll[~consonant].mean() < 0.05

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves({"Elman network": np.array(losses)}, ax=axes[0], ylabel="cross-entropy")
axes[0].axhline(np.log(3) * consonant.mean(), color="grey", ls=":")
plots.plot_sequence(nll[:40], ax=axes[1], ylabel="error (nats)")
axes[1].set_xticks(range(40), letters[seq[1:41]])
axes[1].set_xlabel("next letter")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# If the three words are equally likely, show that no predictor can score better than
# :math:`\ln 3 \approx 1.10` nats on a word-initial consonant, and that the vowels
# can be predicted with zero loss.
#
# A worked solution is in :doc:`/exercises/recurrent`.
