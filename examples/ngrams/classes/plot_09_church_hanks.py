r"""
Church and Hanks' association ratio (1990)
==========================================

Kenneth Church and Patrick Hanks proposed measuring word association for
lexicography with pointwise mutual information over a small window,

.. math::

   I(x, y) = \log_2 \frac{P(x, y)}{P(x)\, P(y)},

where :math:`P(x, y)` counts :math:`y` within a few words after :math:`x`.
Pairs with high scores are collocations, fixed phrases and idioms; the same
statistic, factored, underlies later word embeddings.

Find Shakespeare's strongest collocations.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text
from generativeaikit.ngrams.visualizers import plots

ng = generativeaikit.ngrams
words = text.words(generativeaikit.datasets.shakespeare())
vocab = text.build_vocabulary(words, min_count=2)
ids = vocab.encode(words)
V = len(vocab)

# %%
# Association ratios
# ------------------
# Pairs seen fewer than five times are dropped, since PMI rewards rare
# coincidences.

col = ng.association_ratios(ids, V, window=5, min_count=5)
for (x, y), c, i in zip(col.pairs[:10], col.counts[:10], col.pmi[:10], strict=True):
    print(f"{vocab.tokens[x]:>12} {vocab.tokens[y]:<12} f = {c:3d}  I = {i:5.2f}")
assert np.all(np.diff(col.pmi) <= 0) and col.pmi[0] > 10

# %%
# An independent count
# --------------------
# Recompute the score of the top pair by brute force over the windows.

x, y = col.pairs[0]
N = len(ids)
f_xy = sum(int(np.sum(ids[np.flatnonzero(ids[:-d] == x) + d] == y)) for d in range(1, 5))
f_x, f_y = np.sum(ids == x), np.sum(ids == y)
assert f_xy == col.counts[0]
assert abs(np.log2(N * f_xy / (f_x * f_y)) - col.pmi[0]) < 1e-10

fig, ax = plt.subplots(figsize=(6, 5))
plots.plot_collocations(col, vocab.tokens, top=15, ax=ax)
ax.set_title("Strongest word associations in Shakespeare")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Church and Hanks found that ``window=2`` finds fixed phrases while a
# larger window finds semantic relations. List the 10 pairs with the
# highest score involving "king" for windows 2 and 10.
#
# A worked solution is in :doc:`/exercises/ngrams`.
