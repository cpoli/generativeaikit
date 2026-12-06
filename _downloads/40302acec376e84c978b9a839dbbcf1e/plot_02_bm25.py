r"""
BM25 (1994)
===========

Robertson and Walker's Okapi BM25 came out of the probabilistic relevance model. It
saturates term frequency and normalises by document length,

.. math::

   \operatorname{BM25}(q, d) = \sum_{t \in q} \operatorname{idf}(t)\,
   \frac{\operatorname{tf}_{t,d}\,(k_1 + 1)}
   {\operatorname{tf}_{t,d} + k_1\,(1 - b + b\,|d| / \overline{|d|})},

so a word's tenth occurrence adds little, and a long passage is not rewarded for being
long. :math:`k_1 \approx 1.2` and :math:`b = 0.75` are the usual defaults.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import known_item_queries, shakespeare_passages
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# BM25 against the TF-IDF family
# -------------------------------
# Known-item queries of three words, scored by whether the passage they came from is
# in the top :math:`k`.

corpus = shakespeare_passages()
index = tl.build_index(corpus)
queries, targets = known_item_queries(corpus, 400, 3, seed=1)
ks = (1, 2, 5, 10, 20)
metrics = {
    w: tl.success_at_k(tl.sparse_search(index, queries, k=20, weighting=w).ids, targets, ks)
    for w in tl.WEIGHTINGS
}
for w, m in metrics.items():
    print(f"{w:12s} success@1 = {m.success[0]:.3f}  MRR = {m.mrr:.3f}")
assert all(metrics["bm25"].mrr > m.mrr + 0.05 for w, m in metrics.items() if w != "bm25")

# %%
# Saturation and length normalisation
# -----------------------------------
# :math:`k_1 = 0` ignores term frequency; :math:`b = 0` ignores length. The mean
# reciprocal rank over a grid shows both knobs matter.

k1s = np.array([0.0, 0.6, 1.2, 2.0, 4.0])
bs = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
mrr = np.array(
    [
        [
            tl.success_at_k(tl.sparse_search(index, queries, k=20, k1=k1, b=b).ids, targets, ks).mrr
            for k1 in k1s
        ]
        for b in bs
    ]
)
print(mrr.round(3))
assert mrr[3, 2] > mrr[0, 2] and mrr[3, 2] > mrr[3, 0]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_recall_at_k(ks, {w: m.success for w, m in metrics.items()}, ax=axes[0])
axes[0].set_ylabel("success@k")
plots.plot_heatmap(mrr, [f"{k:g}" for k in k1s], [f"{b:g}" for b in bs], ax=axes[1])
axes[1].set_xlabel("$k_1$")
axes[1].set_ylabel("$b$")
axes[1].set_title("BM25 mean reciprocal rank")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that as :math:`k_1 \to \infty` with :math:`b = 0`, BM25 ranks like the sum of
# :math:`\operatorname{tf}\cdot\operatorname{idf}` over the query words, and that at
# :math:`k_1 = 0` it ranks like the ``"idf"`` weighting (with BM25's IDF).
#
# A worked solution is in :doc:`/exercises/tools`.
