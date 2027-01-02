r"""
Hierarchical softmax (2005)
===========================

Predicting a word with a softmax costs one score per vocabulary entry.
Frederic Morin and Yoshua Bengio placed the words at the leaves of a binary
tree instead, so that a word is a sequence of left-or-right decisions,

.. math::

   \log P(w \mid h) = \sum_{j \in \mathrm{path}(w)}
   \log\sigma(\pm\, u_j^\top h),

and the cost drops from :math:`V` scores to the depth of the leaf. In a
Huffman tree, the choice word2vec made later, frequent words sit near the
root and the mean depth is within one bit of the unigram entropy.

Build the Huffman tree of Shakespeare's most frequent words, check that it
gives a normalized distribution, and train a bigram model with each output
layer.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens

tk = generativeaikit.tokens
words = word_tokens(generativeaikit.datasets.shakespeare().lower())

# %%
# Frequent words get short paths
# ------------------------------

vocab = tk.build_vocab(words, max_size=3000)
counts = np.bincount(vocab.encode(words), minlength=len(vocab))
p = counts / counts.sum()
tree = tk.huffman_tree(counts)
entropy = -(p * np.log2(p)).sum()
mean_depth = p @ tree.depths
print(f"{len(vocab)} words, entropy {entropy:.2f} bits, mean path {mean_depth:.2f} decisions")
assert entropy <= mean_depth < entropy + 1

log_p = tree.log_probs(np.random.default_rng(0).normal(size=(1, len(vocab) - 1)))
print("total probability for random scores:", round(float(np.exp(log_p).sum()), 12))
assert np.isclose(np.exp(log_p).sum(), 1.0, rtol=1e-6)

# %%
# A bigram model with each output layer
# -------------------------------------
# 150 words are enough to compare the quality. The full softmax computes 150
# scores per example, the tree only the ones on the path.

small = tk.build_vocab(words, max_size=150)
ids = small.encode(words)
full = tk.train_output_layer(ids, len(small), "softmax", steps=800)
hier = tk.train_output_layer(ids, len(small), "hierarchical", steps=800)
for name, fit in (("softmax", full), ("hierarchical", hier)):
    print(f"{name:13s} {fit.cross_entropy[-1]:.3f} nats, {fit.scores_per_example:.1f} scores")
assert hier.scores_per_example < 0.06 * full.scores_per_example
assert 0 < hier.cross_entropy[-1] - full.cross_entropy[-1] < 0.1

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].scatter(-np.log2(p), tree.depths, s=6, color="#2563eb")
lim = [0, tree.depths.max() + 1]
axes[0].plot(lim, lim, color="#94a3b8", lw=1)
axes[0].set(xlabel="$-\\log_2 P(w)$ (bits)", ylabel="path length", title="Huffman tree, 3000 words")
axes[1].plot(full.steps, full.cross_entropy, color="#94a3b8", label="softmax")
axes[1].plot(hier.steps, hier.cross_entropy, color="#2563eb", label="hierarchical")
axes[1].set(xlabel="step", ylabel="cross-entropy (nats)", title="Bigram model, 150 words")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace the Huffman tree by a balanced one (equal counts). How many more
# decisions does the average word need?
#
# A worked solution is in :doc:`/exercises/tokens`.
