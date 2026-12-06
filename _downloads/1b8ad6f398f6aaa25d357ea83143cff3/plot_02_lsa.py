r"""
Latent semantic analysis (1990)
===============================

Scott Deerwester, Susan Dumais and colleagues indexed documents by a
term-document matrix :math:`X` and found that a truncated SVD

.. math::

   X \approx X_k = U_k \Sigma_k V_k^\top,
   \qquad \|X - X_k\|_F^2 = \sum_{i > k} \sigma_i^2,

recovered matches that shared no words: the :math:`k` latent dimensions
merge terms that occur in similar documents. By the Eckart-Young theorem
:math:`X_k` is the best rank-:math:`k` approximation, and the rows of
:math:`U_k \Sigma_k` are dense word vectors.

Split Shakespeare into 300-word documents and compute LSA word vectors.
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
documents = [tokens[i : i + 300] for i in range(0, len(tokens), 300)]

# %%
# Weight, then truncate
# ---------------------
# Log-entropy weighting gives words spread over every document (``the``,
# ``and``) weight near zero.

X = tk.log_entropy(tk.term_document(documents, vocab))
s = np.linalg.svd(X, compute_uv=False)
k = 50
error = np.linalg.norm(X - tk.rank_k(X, k))
assert abs(error**2 - np.sum(s[k:] ** 2)) < 1e-8 * np.sum(s**2)
print(
    f"{X.shape[0]} words x {X.shape[1]} documents; rank {k} keeps {1 - error**2 / np.sum(s**2):.1%}"
)

emb = tk.lsa(X, vocab.words, k)
for w in ["brutus", "fairy", "sea"]:
    print(w, [n for n, _ in emb.nearest(w, 5)])
assert emb.similarity("brutus", "cassius") > emb.similarity("brutus", "fairy")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.semilogy(np.arange(1, len(s) + 1), s, color="#2563eb")
ax.axvline(k, color="#94a3b8", ls="--", label=f"k = {k}")
ax.set_xlabel("index i")
ax.set_ylabel(r"singular value $\sigma_i$")
ax.set_title("Spectrum of the weighted term-document matrix")
ax.legend()
fig.tight_layout()

fig, ax = plt.subplots(figsize=(6, 4.5))
plots.plot_embedding_map(
    emb,
    [
        "brutus",
        "cassius",
        "caesar",
        "rome",
        "antony",
        "fairy",
        "fairies",
        "sea",
        "ship",
        "storm",
        "wind",
    ],
    ax,
)
ax.set_title("LSA vectors: words grouped by the plays they occur in")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Compare the nearest neighbours of ``"brutus"`` without the log-entropy
# weighting, and at :math:`k = 10` and :math:`k = 200`. What does the
# weighting remove?
#
# A worked solution is in :doc:`/exercises/tokens`.
