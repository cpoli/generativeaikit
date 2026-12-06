r"""
Measuring and removing bias (2016)
==================================

Tolga Bolukbasi and colleagues showed that word vectors learn the social
associations of their corpus: in news embeddings "man is to computer
programmer as woman is to homemaker". They estimate a gender direction
:math:`g` as the top principal component of defining-pair differences
(he - she, man - woman, ...), measure the bias of a word as
:math:`|\cos(w, g)|`, and **neutralize** words that should carry no such
component,

.. math::

   w \leftarrow \frac{w - (w^\top g)\, g}{\lVert w - (w^\top g)\, g \rVert},

then **equalize** each defining pair so both are equidistant from every
neutral word. Gonen and Goldberg (2019) showed that the association stays
recoverable from neighbourhoods afterwards.

Measure and remove a gender direction in Shakespeare skip-gram vectors.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens

tk = generativeaikit.tokens
tokens = word_tokens(generativeaikit.datasets.shakespeare())
vocab = tk.build_vocab(tokens, min_count=5, max_size=3000)
emb = tk.train_word2vec(tokens, vocab, dim=24, seed=0)

# %%
# A direction from defining pairs
# -------------------------------

pairs = [("he", "she"), ("him", "her"), ("his", "her"), ("man", "woman"),
         ("king", "queen"), ("lord", "lady"), ("son", "daughter")]  # fmt: skip
g = tk.bias_direction(emb, pairs)
neutral = ["soldier", "servant", "nurse", "fool", "friend", "enemy",
           "beauty", "honour", "sword", "war", "gentle", "fair"]  # fmt: skip
gu = g / np.linalg.norm(g)
before = emb.unit()[[emb.index(w) for w in neutral]] @ gu
print(f"DirectBias before {tk.direct_bias(emb, neutral, g):.3f}")

fixed = tk.equalize(tk.neutralize(emb, neutral, g), [("he", "she"), ("man", "woman")], g)
after = tk.direct_bias(fixed, neutral, g)
print(f"DirectBias after  {after:.2e}")
assert tk.direct_bias(emb, neutral, g) > 0.05 and after < 1e-10
d_he = [fixed.similarity(w, "he") for w in neutral]
d_she = [fixed.similarity(w, "she") for w in neutral]
assert np.allclose(d_he, d_she)

fig, ax = plt.subplots(figsize=(6, 3.5))
order = np.argsort(before)
ax.barh(np.array(neutral)[order], before[order], color="#2563eb", label="before")
ax.barh(np.array(neutral)[order], (fixed.unit()[[fixed.index(w) for w in neutral]] @ gu)[order],
        color="#dc2626", label="after neutralize")  # fmt: skip
ax.axvline(0, color="#94a3b8")
ax.set_xlabel(r"$\cos(w, g)$ (he side < 0 < she side, or the reverse)")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Following Gonen and Goldberg, label each neutral word by the sign of its
# original :math:`\cos(w, g)` and predict that label from its 5 nearest
# neighbours *after* neutralizing. How often is it still right?
#
# A worked solution is in :doc:`/exercises/tokens`.
