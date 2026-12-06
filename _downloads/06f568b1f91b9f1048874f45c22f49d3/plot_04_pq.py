r"""
Product quantization (2011)
===========================

Jégou, Douze and Schmid compressed vectors to a few bytes for search in memory. Split a
vector into :math:`m` sub-vectors, run k-means with :math:`k^*` centroids in each block,
and store the centroid indices: :math:`m \log_2 k^*` bits. A query's distance to a
stored vector is a sum of table look-ups,

.. math::

   \lVert q - x \rVert^2 \approx \sum_{j=1}^{m}
   \lVert q^{(j)} - c^{(j)}_{i_j(x)} \rVert^2,

the asymmetric distance: the query is exact, only the database is quantized.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import shakespeare_passages
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Codes and reconstructions
# -------------------------
# 64-dimensional unit LSA vectors take 512 bytes as float64. With 16 blocks of 64
# centroids a code is 12 bytes.

corpus = shakespeare_passages()
X, _ = tl.tfidf_matrix(corpus, n_terms=2000)
Z = tl.lsa(X, 64)
rng = np.random.default_rng(0)
Q = Z[rng.choice(len(Z), 200, replace=False)]
truth = tl.exact_search(Z, Q, k=10, metric="l2")

pq = tl.ProductQuantizer(m=16, k_sub=64, seed=0).fit(Z)
codes = pq.encode(Z)
rel = np.linalg.norm(pq.decode(codes) - Z, axis=1).mean()
print(f"codes {codes.shape}, {pq.code_bytes:.0f} bytes each, relative error {rel:.3f}")
assert codes.shape == (len(Z), 16) and pq.code_bytes == 12 and rel < 0.6

# %%
# Recall against memory
# ---------------------
# More blocks or more centroids per block: more bytes, better recall. Every stored
# vector is scored, but by look-ups instead of 64-dimensional products.

cost, recall = [], []
for m, k_sub in ((4, 16), (8, 16), (16, 16), (16, 64), (32, 64)):
    q = tl.ProductQuantizer(m=m, k_sub=k_sub, seed=0).fit(Z)
    cost.append(q.code_bytes)
    recall.append(tl.recall_at_k(q.search(Q, k=10), truth))
    print(f"m = {m:2d}, k* = {k_sub}: {q.code_bytes:4.0f} bytes, recall@10 {recall[-1]:.3f}")
assert np.all(np.diff(recall) > 0) and recall[-1] > 0.7

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_recall_cost({"PQ": (cost, recall)}, ax=ax)
ax.set_xlabel("bytes per stored vector")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that the asymmetric distance never has a larger expected error than the
# symmetric one, which quantizes the query too, and measure both with
# ``pq.decode(pq.encode(Q))``.
#
# A worked solution is in :doc:`/exercises/tools`.
