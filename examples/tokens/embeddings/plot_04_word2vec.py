r"""
word2vec (2013)
===============

Tomas Mikolov and colleagues dropped the hidden layer: skip-gram with
negative sampling trains two tables, word vectors :math:`v_w` and context
vectors :math:`u_c`, so that a logistic classifier separates the observed
(word, context) pairs from :math:`k` random ones,

.. math::

   \mathcal{L} = -\log\sigma(u_c^\top v_w)
   - \sum_{i=1}^{k} \log\sigma(-u_{n_i}^\top v_w),
   \qquad n_i \sim P(w)^{3/4}.

Each update touches :math:`k + 2` rows, so training is a few lines of NumPy
and runs over a billion words in hours. Levy and Goldberg (2014) later showed
that the optimum is a shifted PMI matrix, which links this example to the
counting one.

Train 24-dimensional skip-gram vectors on Shakespeare.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
tokens = word_tokens(generativeaikit.datasets.shakespeare())
vocab = tk.build_vocab(tokens, min_count=5, max_size=3000)

# %%
# Skip-gram with negative sampling
# --------------------------------
# A window of 2, 5 negatives, frequent words subsampled, three epochs.

emb = tk.train_word2vec(tokens, vocab, dim=24, window=2, negatives=5, epochs=3, seed=0)
print(f"{len(vocab)} x {emb.dim} vectors; loss {emb.losses[0]:.3f} -> {emb.losses[-1]:.3f}")
assert emb.losses[-1] < emb.losses[0]
for w in ["he", "king", "night"]:
    print(w, [n for n, _ in emb.nearest(w, 5)])

rank = tk.analogy_rank(emb, "he", "his", "she", "her")
print("he : his :: she : ?", tk.analogy(emb, "he", "his", "she", k=3), f"(her is rank {rank})")
assert rank == 1

words = ["he", "she", "him", "her", "his", "king", "queen", "lord", "lady",
         "day", "night", "morning", "eye", "hand", "heart"]  # fmt: skip
fig, ax = plt.subplots(figsize=(6, 4.5))
plots.plot_embedding_map(emb, words, ax)
ax.set_title("Skip-gram vectors, top two principal components")
fig.tight_layout()

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(np.arange(1, len(emb.losses) + 1), {"SGNS loss": emb.losses}, "epoch", "loss", ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Set ``negatives=1`` and ``negatives=15``. How do training time and the
# rank of ``her`` change?
#
# A worked solution is in :doc:`/exercises/tokens`.
