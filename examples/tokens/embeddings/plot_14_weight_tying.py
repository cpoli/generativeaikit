r"""
Weight tying (2016)
===================

A language model holds two vectors per word: a row of the input embedding
:math:`E` and a row of the output layer. Ofir Press and Lior Wolf, and
independently Hakan Inan, Khashayar Khosravi and Richard Socher, used one
table for both,

.. math::

   P(w \mid h) = \mathrm{softmax}(E h)_w,

which removes :math:`V d` parameters, most of a small model. On the
benchmarks of the time the tied models were also better.

Train a one-layer transformer on Shakespeare words both ways. At this scale
the saving is real and the loss stays level; the improvement the papers
report does not appear.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens

tk = generativeaikit.tokens
words = word_tokens(generativeaikit.datasets.shakespeare().lower())
held_out = word_tokens(generativeaikit.datasets.shakespeare("val").lower())
vocab = tk.build_vocab(words, max_size=1000)
train, val = vocab.encode(words)[:30_000], vocab.encode(held_out)[:4000]

# %%
# One table or two
# ----------------

runs = {
    name: tk.train_language_model(train, val, len(vocab), tied, d_model=64, steps=600)
    for name, tied in (("tied", True), ("untied", False))
}
for name, run in runs.items():
    print(f"{name:7s} {run.parameters:7,d} parameters, best loss {run.val_loss.min():.3f} nats")
tied, untied = runs["tied"], runs["untied"]
saved = untied.parameters - tied.parameters
print(f"saved {saved:,d} = V d, {saved / untied.parameters:.0%} of the model")
assert saved == len(vocab) * 64
assert abs(tied.val_loss.min() - untied.val_loss.min()) < 0.05

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].bar(list(runs), [r.parameters / 1e3 for r in runs.values()], color=["#2563eb", "#94a3b8"])
axes[0].set(ylabel="parameters (thousands)", title="Model size")
axes[1].plot(tied.steps, tied.val_loss, "o-", color="#2563eb", label="tied")
axes[1].plot(untied.steps, untied.val_loss, "o-", color="#94a3b8", label="untied")
axes[1].set(xlabel="step", ylabel="validation loss (nats)", title="Held-out words")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# What share of the parameters does tying save for vocabularies of 250, 1000
# and 4000 words?
#
# A worked solution is in :doc:`/exercises/tokens`.
