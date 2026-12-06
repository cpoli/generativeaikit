r"""
ColBERT: late interaction (2020)
================================

Khattab and Zaharia kept one vector per token instead of pooling a passage into one. The
score sums, over query tokens, the best match among the passage's tokens,

.. math::

   s(q, p) = \sum_{i \in q} \max_{j \in p} E(q_i)^\top E(p_j),

the MaxSim operator. Passage token vectors are still computed offline, so the query
cost is a matrix product per candidate, and an exact word match stays a sharp signal
instead of one more term in an average.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import shakespeare_passages
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools


def split(p, lo, hi):
    return tl.QueryPassagePairs(
        p.queries[lo:hi], p.passages[lo:hi], p.query_terms[lo:hi], p.n_vocab
    )


# %%
# One vector against many
# -----------------------
# Same pairs, same width, same training budget for both retrievers. ColBERT wins while
# some query words match the passage exactly. With every word swapped it loses here:
# with no exact match left, its per-token maxima are noisy, and 300 steps on 1000 pairs
# are too few to learn the synonyms as sharply as the pooled encoder does.

corpus = shakespeare_passages()
rates = {}
for replace in (0.0, 0.5, 1.0):
    pairs = tl.lexical_gap_pairs(corpus, 1200, replace=replace, max_vocab=200, seed=0)
    train, test = split(pairs, 0, 1000), split(pairs, 1000, 1200)
    for name, cls in (("DPR", tl.DualEncoder), ("ColBERT", tl.ColBERT)):
        model = cls(pairs.n_vocab, dim=16, seed=0)
        tl.train_retriever(model, train, steps=300, batch=64, seed=0)
        res = tl.dense_search(model, test.queries, test.passages, k=1)
        rates[f"{name}\nreplace {replace:g}"] = float(
            tl.success_at_k(res.ids, np.arange(200), (1,)).success[0]
        )
        if replace == 0.5 and name == "ColBERT":
            colbert, half = model, test
for name, r in rates.items():
    print(name.replace("\n", ", "), f"success@1 = {r:.3f}")
assert rates["ColBERT\nreplace 0"] > 0.95 > rates["DPR\nreplace 0"]
assert rates["ColBERT\nreplace 0.5"] > rates["DPR\nreplace 0.5"] + 0.2
assert rates["DPR\nreplace 1"] > rates["ColBERT\nreplace 1"]

# %%
# MaxSim, token by token
# ----------------------
# Query tokens (rows) against the tokens of their passage (columns). Exact words light
# up one cell; a synonym lights up the word it stands for.

q, p = half.queries[:1], half.passages[:1]
with generativeaikit.neural.no_grad():
    sim = (colbert.encode(q).data[0] @ colbert.encode(p).data[0].T)[:, p[0] > 0]
print("best column per query token:", sim.argmax(1).tolist())

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_rates(rates, ylabel="success@1 on held-out passages", ax=axes[0])
plots.plot_heatmap(sim, ylabels=list(half.query_terms[0]), ax=axes[1])
axes[1].set_xlabel("passage token")
axes[1].set_title("MaxSim similarities")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# ColBERT stores one vector per passage token. For 200 passages of 32 tokens and
# ``dim=16``, how many floats is that against DPR's index? Count the multiply-adds per
# query for each.
#
# A worked solution is in :doc:`/exercises/tools`.
