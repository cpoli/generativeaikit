r"""
The distributional hypothesis (1954)
====================================

Zellig Harris argued that words which occur in the same environments tend
to have similar meanings: their distribution is evidence of their meaning.
A direct way to act on this is to describe each word by the contexts it
occurs in. Count co-occurrences :math:`c(w, c)` within a small window, then
keep only the associations that are stronger than chance, the positive
pointwise mutual information

.. math::

   \operatorname{PPMI}(w, c) = \max\Big(0,\ \log \frac{P(w, c)}{P(w)\, P_\alpha(c)}\Big),

with the context distribution smoothed as :math:`P_\alpha(c) \propto c(c)^{0.75}`.
Each row of the PPMI matrix is a (sparse, high-dimensional) word vector.

Build PPMI vectors for the 3000 most frequent Shakespeare words.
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
# Words that share contexts
# -------------------------
# No training, only counting: pronouns end up near pronouns and body parts
# near body parts.

emb = tk.ppmi_embeddings(tokens, vocab, window=2)
print(f"{len(tokens)} tokens, {len(vocab)} words, vectors of size {emb.dim}")
for w in ["he", "hand", "love"]:
    print(w, [n for n, _ in emb.nearest(w, 5)])

groups = {
    "pronoun": ["he", "she", "him", "her", "they"],
    "body": ["hand", "eye", "heart", "head", "face"],
}
words = [w for g in groups.values() for w in g]
U = emb.unit()[[emb.index(w) for w in words]]
S = U @ U.T
within = np.mean([S[i, j] for i in range(10) for j in range(10) if i != j and i // 5 == j // 5])
between = np.mean([S[i, j] for i in range(10) for j in range(10) if i // 5 != j // 5])
print(f"mean cosine within groups {within:.3f}, between {between:.3f}")
assert within > 1.3 * between

fig, ax = plt.subplots(figsize=(5, 4.2))
plots.plot_similarity(emb, words, ax)
ax.set_title("PPMI cosine similarity")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Rebuild the vectors with windows of 1, 2, 5 and 10 words. How does the
# within/between ratio change, and which neighbours of ``"love"`` appear
# only with wide windows?
#
# A worked solution is in :doc:`/exercises/tokens`.
