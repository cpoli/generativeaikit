r"""
PageRank: ranking by links (1998)
=================================

Brin and Page ranked web pages by who links to them. A random surfer follows a link of the
current page with probability :math:`d` and otherwise jumps to a random page; the rank of
a page is the fraction of time the surfer spends there,

.. math::

   r_j = \frac{1-d}{N} + d \sum_{i \to j} \frac{r_i}{\deg(i)}.

A link counts for more when it comes from a page that ranks well and links to little else.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

tl = generativeaikit.tools


def place(score, page):
    return 1 + int((score > score[page]).sum())


# %%
# The power method
# ----------------
# Applying the equation repeatedly converges to its solution, and each pass shrinks the
# error by at least the factor :math:`d = 0.85`. On this random graph it shrinks faster.
# PageRank also separates pages with the same number of incoming links.

web = tl.web_graph(200, seed=0)
result = tl.pagerank(web.links)
in_degree = web.links.sum(axis=0)
ratio = (result.residuals[-1] / result.residuals[4]) ** (1 / (len(result.residuals) - 5))
same = result.rank[in_degree == 6] * 200
print(f"{len(result.residuals)} iterations, error ratio {ratio:.2f} per iteration")
print(f"six incoming links: rank from {same.min():.2f} to {same.max():.2f} times the mean")
assert ratio < 0.85
assert np.isclose(result.rank.sum(), 1, rtol=1e-6)
assert same.max() > 2 * same.min()

# %%
# A link farm
# -----------
# The owner of the worst page creates pages whose only link points to it. Each farm page
# has the rank of a teleport and nothing more, but enough of them carry the target to the
# top. If the surfer teleports only to ten trusted pages, the farm has no rank to give.
# The ten are picked here by the hidden quality; a real engine needs human judgement.

farms = (0, 5, 10, 20, 50, 100)
places = {"in-degree": [], "PageRank": [], "trusted teleport": []}
for m in farms:
    g = tl.web_graph(200, farm=m, seed=0)
    trust = np.zeros(len(g.links))
    trust[np.argsort(-g.quality)[:10]] = 1
    places["in-degree"].append(place(g.links.sum(axis=0), g.target))
    places["PageRank"].append(place(tl.pagerank(g.links).rank, g.target))
    places["trusted teleport"].append(place(tl.pagerank(g.links, teleport=trust).rank, g.target))
for name, p in places.items():
    print(f"{name:17s}", p)
assert places["PageRank"][0] > 100 and places["PageRank"][-1] <= 3
assert min(places["trusted teleport"]) > 100

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(in_degree, result.rank * 200, s=14)
axes[0].set_xlabel("incoming links")
axes[0].set_ylabel("PageRank / mean")
axes[0].set_title("Same number of links, different rank")
for name, p in places.items():
    axes[1].plot(farms, p, "o-", label=name)
axes[1].invert_yaxis()
axes[1].set_xlabel("farm pages")
axes[1].set_ylabel("place of the target (1 = top)")
axes[1].set_title("A link farm lifts the worst page")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A page has no incoming links. Its owner adds :math:`m` farm pages that link only to it.
# By what factor does its PageRank grow, if :math:`N` counts all pages? How many farm
# pages does a factor of 10 take at :math:`d = 0.85`?
#
# A worked solution is in :doc:`/exercises/tools`.
