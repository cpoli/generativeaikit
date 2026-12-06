r"""
Inverse document frequency and TF-IDF (1972)
============================================

Spärck Jones argued that a query word should count for less the more documents contain
it. With :math:`N` documents of which :math:`n_t` contain term :math:`t`, the weight is

.. math::

   \operatorname{idf}(t) = \log \frac{N}{n_t}, \qquad
   w_{t,d} = \operatorname{tf}_{t,d}\,\operatorname{idf}(t),

and Salton's vector space model ranks documents by the cosine between the query's and
the document's TF-IDF vectors. Here the documents are Shakespeare passages and each query
is a few words drawn from one passage, its only relevant document.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import known_item_queries, shakespeare_passages
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Rare words carry the information
# --------------------------------
# "the" is in almost every passage, so it says nothing about which one a query is from.

corpus = shakespeare_passages()
index = tl.build_index(corpus)
print(f"{len(corpus)} passages, {len(index.vocab)} distinct words")
for word in ("the", "love", "brutus", "ducats"):
    print(f"idf({word!r}) = {index.idf(word):.2f}")
assert index.idf("the") < index.idf("love") < index.idf("ducats")

# %%
# Weighting schemes on known-item queries
# ---------------------------------------
# Coordination counts matched words; ``idf`` sums their weights; ``tf-idf`` is the
# cosine. The relevant passage always matches every query word, so IDF only reorders
# the passages that match some of them. The cosine divides by the passage's norm,
# which favours short passages over the long one the words came from.

ks = (1, 2, 5, 10, 20)
success = {}
for length in (2, 4):
    queries, targets = known_item_queries(corpus, 400, length, seed=0)
    for w in ("coordination", "idf", "tf-idf"):
        result = tl.sparse_search(index, queries, k=20, weighting=w)
        success[f"{w}, {length} words"] = tl.success_at_k(result.ids, targets, ks).success
for name, s in success.items():
    print(f"{name:22s} success@1 = {s[0]:.3f}  @10 = {s[3]:.3f}")
assert np.all(success["idf, 4 words"] >= success["coordination, 4 words"])
assert success["tf-idf, 4 words"][3] > 0.9 and success["tf-idf, 2 words"][3] > 0.6

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_recall_at_k(ks, success, ax=ax)
ax.set_ylabel("success@k (relevant passage in the top k)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that for a one-word query, ranking by TF-IDF cosine is the same as ranking by
# :math:`\operatorname{tf}_{t,d} / \lVert w_d \rVert`, so the IDF of the query word
# plays no part. Check it with ``index.scores``.
#
# A worked solution is in :doc:`/exercises/tools`.
