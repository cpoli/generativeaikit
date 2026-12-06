r"""
Locality-sensitive hashing (1998)
=================================

Indyk and Motwani made sublinear near-neighbour search possible with hash functions that
collide more often for close points. Charikar's random hyperplanes give one for the
angle :math:`\theta` between two vectors: a bit is the side of a random hyperplane, and

.. math::

   \Pr[h(x) = h(y)] = 1 - \frac{\theta(x, y)}{\pi}.

:math:`b` bits form a bucket key, so a near pair collides with probability
:math:`(1 - \theta/\pi)^b`; :math:`L` independent tables bring it back up. Only the
union of the query's buckets is scored exactly.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import shakespeare_passages
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Passage vectors and the brute-force truth
# -----------------------------------------
# 64-dimensional LSA vectors of the TF-IDF matrix; 200 passages serve as queries.

corpus = shakespeare_passages()
X, _ = tl.tfidf_matrix(corpus, n_terms=2000)
Z = tl.lsa(X, 64)
rng = np.random.default_rng(0)
Q = Z[rng.choice(len(Z), 200, replace=False)]
truth = tl.exact_search(Z, Q, k=10)

# %%
# The collision probability
# -------------------------
# One hyperplane bit, measured over many pairs, against :math:`1 - \theta/\pi`.

one_bit = tl.HyperplaneLSH(n_bits=1, n_tables=200, seed=0).fit(Z[:300])
codes = one_bit.hash(Z[:300]).T
same = (codes[:, None, :] == codes[None, :, :]).mean(-1)
U = Z[:300] / np.linalg.norm(Z[:300], axis=1, keepdims=True)
theta = np.arccos(np.clip(U @ U.T, -1, 1))
err = np.abs(same - (1 - theta / np.pi))[np.triu_indices(300, 1)].mean()
print(f"mean |measured - (1 - theta/pi)| = {err:.3f}")
assert err < 0.05

# %%
# Recall against cost
# -------------------
# Fewer bits make bigger buckets: more candidates scored, higher recall.

points = {}
for tables in (8, 16):
    cost, recall = [], []
    for bits in (4, 6, 8, 10):
        res = tl.HyperplaneLSH(bits, tables, seed=0).fit(Z).search(Q, k=10)
        cost.append(res.n_scored.mean())
        recall.append(tl.recall_at_k(res, truth))
        print(f"L = {tables:2d}, b = {bits:2d}: recall@10 {recall[-1]:.3f}, {cost[-1]:.0f} scored")
    points[f"LSH, L = {tables}"] = (cost, recall)
assert np.all(np.diff(points["LSH, L = 16"][0]) < 0)
assert points["LSH, L = 16"][1][0] > 0.9 and points["LSH, L = 16"][0][0] < len(Z)

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_recall_cost(points, total=len(Z), ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For a pair at angle :math:`\theta`, write the probability that it shares a bucket in
# at least one of :math:`L` tables of :math:`b` bits, and find the :math:`L` that gives
# 90% for :math:`\theta = \pi/4` and :math:`b = 8`.
#
# A worked solution is in :doc:`/exercises/tools`.
