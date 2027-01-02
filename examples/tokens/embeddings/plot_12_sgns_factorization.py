r"""
Word2vec as matrix factorization (2014)
=======================================

Word2vec looked like a neural alternative to counting. Omer Levy and Yoav
Goldberg showed that it is counting. Setting the derivative of the expected
negative-sampling loss to zero for each pair gives

.. math::

   v_w \cdot u_c = \log\frac{P(w, c)}{P(w)\,P(c)} - \log k,

the pointwise mutual information shifted by :math:`\log k`, whenever the
dimension is large enough. A smaller dimension gives a weighted low-rank
approximation of the same matrix.

Minimize the exact expected loss on Shakespeare counts for growing
dimensions and watch the product of the two tables become the shifted PMI.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens

tk = generativeaikit.tokens
words = word_tokens(generativeaikit.datasets.shakespeare().lower())
vocab = tk.build_vocab(words, max_size=60)

# %%
# The matrix hidden in the loss
# -----------------------------
# Half a count is added everywhere, because a pair that never occurs would
# have a PMI of minus infinity.

X = tk.cooccurrence(vocab.encode(words), len(vocab), window=5) + 0.5
target = tk.shifted_pmi(X, negatives=5)
best = tk.sgns_objective(target, X, 5, 0.75)
dims = [2, 8, 20, 60]
products, gaps, corr = {}, [], []
for d in dims:
    W, C = tk.factorize_sgns(X, d, negatives=5)
    products[d] = W @ C.T
    gaps.append(tk.sgns_objective(products[d], X, 5, 0.75) - best)
    corr.append(np.corrcoef(products[d].ravel(), target.ravel())[0, 1])
    print(f"d = {d:2d}: loss above optimum {gaps[-1]:.1e}, correlation {corr[-1]:.4f}")
largest = np.abs(products[60] - target).max()
print(f"largest entry-wise difference at d = 60: {largest:.3f}")
assert corr[0] < 0.7 < 0.999 < corr[-1]
assert all(g >= 0 for g in gaps)
assert largest < 0.05

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True, sharey=True)
for ax, d in zip(axes, (2, 20, 60), strict=True):
    ax.scatter(target.ravel(), products[d].ravel(), s=3, color="#2563eb")
    ax.plot([target.min(), target.max()], [target.min(), target.max()], color="#dc2626", lw=1)
    ax.set(xlabel="shifted PMI", title=f"d = {d}")
axes[0].set_ylabel("$v_w \\cdot u_c$")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The theory says that the number of negatives only shifts the matrix. Check
# it for :math:`k = 1` and :math:`k = 15`.
#
# A worked solution is in :doc:`/exercises/tokens`.
