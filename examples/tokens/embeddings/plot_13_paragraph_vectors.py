r"""
Paragraph vectors (2014)
========================

Quoc Le and Tomas Mikolov gave each document its own row in the embedding
table and trained it like a word: in the bag-of-words form the document
vector :math:`d` predicts the words of its document against :math:`k` noise
words,

.. math::

   \ell = -\log\sigma(d \cdot o_w)
   - \sum_{j=1}^{k} \log\sigma(-d \cdot o_{n_j}).

Documents that use the same words end up close together, with no labels.

Write 120 short documents about four topics, mostly in words that all topics
share, and see whether the vectors find the topics.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

tk = generativeaikit.tokens

# %%
# Documents with a faint topic
# ----------------------------
# Words 0-19 are common to every topic, and each topic has ten of its own.

rng = np.random.default_rng(0)
topic = np.arange(120) % 4
docs = [
    np.where(
        rng.random(40) < 0.4, 20 + 10 * k + rng.integers(10, size=40), rng.integers(20, size=40)
    )
    for k in topic
]


def neighbour_accuracy(M):
    """Share of documents whose nearest neighbour has the same topic."""
    U = M / np.linalg.norm(M, axis=1, keepdims=True)
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    return float((topic[S.argmax(axis=1)] == topic).mean())


accuracy = {}
for epochs in (1, 5, 30):
    D, losses = tk.paragraph_vectors(docs, 60, dim=8, epochs=epochs)
    accuracy[epochs] = neighbour_accuracy(D)
    print(f"{epochs:2d} epochs: nearest neighbour on topic {accuracy[epochs]:.2f}")
assert accuracy[30] > 0.95
assert losses[-1] < losses[0]

xy = (D - D.mean(0)) @ np.linalg.svd(D - D.mean(0), full_matrices=False)[2][:2].T
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for k, colour in enumerate(("#2563eb", "#dc2626", "#94a3b8", "#16a34a")):
    axes[0].scatter(*xy[topic == k].T, s=16, color=colour, label=f"topic {k}")
axes[0].set(xlabel="PC 1", ylabel="PC 2", title="Document vectors")
axes[0].legend()
axes[1].plot(np.arange(1, 31), losses, color="#2563eb")
axes[1].set(xlabel="epoch", ylabel="loss per word", title="Training")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Shorten the documents to 5 and 10 words. When do the vectors stop finding
# the topic?
#
# A worked solution is in :doc:`/exercises/tokens`.
