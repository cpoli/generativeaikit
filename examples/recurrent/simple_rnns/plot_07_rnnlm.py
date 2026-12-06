r"""
Recurrent neural network language models (2010)
================================================

Tomáš Mikolov and colleagues trained an Elman network to predict the next word of
real text and beat the best smoothed n-gram models of the day in perplexity,

.. math::

   \mathrm{PPL} = \exp\Big(-\frac1T \sum_t \log p(x_t \mid h_{t-1})\Big),

because the hidden state summarizes an unbounded history where an n-gram sees only
:math:`n - 1` tokens. Here the same comparison runs on characters of Shakespeare: an
add-one bigram model against a 64-unit Elman network trained for 400 steps.

Fit both models and compare validation perplexity.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import datasets as ds
from generativeaikit import neural as nn
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Data
# ----

text = ds.shakespeare()[:200_000]
tok = ds.CharTokenizer.from_text(text)
ids = np.asarray(tok.encode(text))
V = tok.vocab_size
split = int(0.9 * ids.size)
train, valid = ids[:split], ids[split:]
print(f"{V} characters, {train.size} training and {valid.size} validation tokens")

# %%
# The bigram baseline
# -------------------

counts = np.ones((V, V))
np.add.at(counts, (train[:-1], train[1:]), 1)
probs = counts / counts.sum(axis=1, keepdims=True)
bigram_ppl = float(np.exp(-np.log(probs[valid[:-1], valid[1:]]).mean()))

# %%
# The recurrent model
# -------------------

model = rc.RecurrentNet(V, 64, kind="elman", seed=0)
print("parameters:", model.num_parameters())
opt = nn.Adam(model.parameters(), lr=0.01)
losses = []
for _, batch in zip(range(400), ds.batches(train, 32, 16, seed=0), strict=False):
    opt.zero_grad()
    loss = rc.sequence_loss(model(batch.x), batch.y)
    loss.backward()
    opt.step()
    losses.append(loss.item())

with nn.no_grad():
    rows = valid[:4000].reshape(10, 400)
    logits = model(rows[:, :-1]).data
logp = logits - np.max(logits, axis=-1, keepdims=True)
logp -= np.log(np.exp(logp).sum(axis=-1, keepdims=True))
rnn_ppl = float(np.exp(-np.take_along_axis(logp, rows[:, 1:, None], axis=-1).mean()))
print(f"validation perplexity: bigram {bigram_ppl:.2f}, Elman RNN {rnn_ppl:.2f}")
assert rnn_ppl < bigram_ppl - 2

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_curves(
    {"Elman RNN (train)": np.exp(np.array(losses))}, ax=ax, ylabel="perplexity", logy=True
)
ax.axhline(bigram_ppl, color="grey", ls="--", label="add-one bigram (valid)")
ax.axhline(rnn_ppl, color="black", ls=":", label="Elman RNN (valid)")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that a bigram model's perplexity can never exceed the vocabulary size when its
# rows are uniform, and compute the uniform model's perplexity on this text.
#
# A worked solution is in :doc:`/exercises/recurrent`.
