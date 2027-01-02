r"""
Sentence-BERT: siamese sentence embeddings (2019)
=================================================

Averaging word vectors is a crude sentence vector, and plain BERT states are
little better for comparing sentences. Nils Reimers and Iryna Gurevych passed
both sentences of a labelled pair through the same encoder, pooled, and
trained the cosine itself,

.. math::

   \mathcal{L} = \frac{1}{N} \sum_{(a, b)}
   \bigl(\cos(u_a, u_b) - y_{ab}\bigr)^2,

so that search needs one vector per sentence and a dot product.

The encoder here is a table of word vectors instead of BERT. The sentences
are mostly function words with large vectors, which swamp the average until
the pairs teach it what to ignore.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

tk = generativeaikit.tokens
rng = np.random.default_rng(0)

# %%
# Sentences: six function words, two topic words
# ----------------------------------------------

V0 = rng.normal(size=(60, 16))
V0[:20] *= 3


def sentences(n):
    """Word ids of n sentences and their topics."""
    k = rng.integers(4, size=n)
    ids = [np.r_[rng.integers(20, size=6), 20 + 10 * t + rng.integers(10, size=2)] for t in k]
    return np.array(ids), k


S, topic = sentences(300)
S_new, topic_new = sentences(300)
pairs = rng.integers(300, size=(1500, 2))
same = (topic[pairs[:, 0]] == topic[pairs[:, 1]]).astype(float)
V, losses = tk.train_siamese(S, pairs, same, V0)


def cosines(vectors):
    """Cosines between all new sentences, and whether each pair shares a topic."""
    U = tk.mean_pool(S_new, vectors)
    i, j = np.triu_indices(len(U), 1)
    return (U @ U.T)[i, j], topic_new[i] == topic_new[j]


def search_accuracy(vectors):
    """Share of new sentences whose nearest neighbour has the same topic."""
    U = tk.mean_pool(S_new, vectors)
    C = U @ U.T
    np.fill_diagonal(C, -np.inf)
    return float((topic_new[C.argmax(axis=1)] == topic_new).mean())


before, after = search_accuracy(V0), search_accuracy(V)
print(f"nearest neighbour on topic: {before:.2f} -> {after:.2f} (chance 0.25)")
norms = [[np.linalg.norm(M[s], axis=1).mean() for s in (slice(20), slice(20, 60))] for M in (V0, V)]
print(
    "mean norm (function, topic words): before",
    np.round(norms[0], 1),
    "after",
    np.round(norms[1], 1),
)
assert before < 0.4 and after > 0.95
assert norms[0][0] > norms[0][1] and norms[1][0] < norms[1][1]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
bins = np.linspace(-1, 1, 41)
for ax, M, title in zip(
    axes, (V0, V), ("Mean of word vectors", "After siamese training"), strict=True
):
    c, match = cosines(M)
    ax.hist(c[~match], bins, density=True, color="#94a3b8", label="different topic")
    ax.hist(c[match], bins, density=True, color="#2563eb", alpha=0.7, label="same topic")
    ax.set(xlabel="cosine of two new sentences", title=title)
axes[0].set_ylabel("density")
axes[0].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How many labelled pairs are needed? Train with 30, 100 and 1500.
#
# A worked solution is in :doc:`/exercises/tokens`.
