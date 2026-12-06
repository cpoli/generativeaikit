r"""
Hierarchical navigable small-world graphs (2016)
================================================

Malkov and Yashunin's HNSW is a proximity graph with skip-list layers. A node's top
layer is drawn as

.. math::

   \ell = \lfloor -\ln(u)\, m_L \rfloor, \qquad u \sim U(0, 1),\ m_L = 1 / \ln M,

so each layer holds about :math:`1/M` of the one below. A search descends greedily
through the sparse layers to a good entry point, then runs a best-first beam of width
``ef`` on the full bottom layer. Cost grows roughly with :math:`\log N`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import shakespeare_passages
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Layers
# ------

corpus = shakespeare_passages()
X, _ = tl.tfidf_matrix(corpus, n_terms=2000)
Z = tl.lsa(X, 64)
rng = np.random.default_rng(0)
Q = Z[rng.choice(len(Z), 200, replace=False)]
truth = tl.exact_search(Z, Q, k=10, metric="l2")

levels = tl.hnsw_levels(len(Z), M=8, seed=0)
sizes = np.bincount(levels)
print("nodes per top layer:", sizes.tolist())
assert sizes[0] > 5 * sizes[1]

# %%
# Recall against cost, with LSH for comparison
# --------------------------------------------
# The beam width ``ef`` is a search-time knob: the graph is built once.

graph = tl.HNSW(M=8, ef_construction=50, seed=0).add(Z)
hnsw_cost, hnsw_recall = [], []
for ef in (10, 20, 50, 100):
    res = graph.search(Q, k=10, ef=ef)
    hnsw_cost.append(res.n_scored.mean())
    hnsw_recall.append(tl.recall_at_k(res, truth))
    print(f"ef = {ef:3d}: recall@10 {hnsw_recall[-1]:.3f}, {hnsw_cost[-1]:.0f} scored")
lsh_cost, lsh_recall = [], []
for bits in (4, 6, 8):
    res = tl.HyperplaneLSH(bits, 16, seed=0).fit(Z).search(Q, k=10)
    lsh_cost.append(res.n_scored.mean())
    lsh_recall.append(tl.recall_at_k(res, truth))
assert hnsw_recall[2] > 0.95 and hnsw_cost[2] < len(Z) / 4
assert hnsw_recall[2] > lsh_recall[1] and hnsw_cost[2] < lsh_cost[1]  # better and cheaper

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_recall_cost(
    {"HNSW": (hnsw_cost, hnsw_recall), "LSH, L = 16": (lsh_cost, lsh_recall)},
    total=len(Z),
    ax=ax,
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that the expected number of layers a node joins is :math:`1 + 1/(M - 1)` for
# :math:`m_L = 1/\ln M`, and check it against ``tl.hnsw_levels``.
#
# A worked solution is in :doc:`/exercises/tools`.
