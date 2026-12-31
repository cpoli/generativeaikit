r"""
Cross-encoder re-ranking (2019)
===============================

A bi-encoder embeds query and passage separately, so passages can be indexed in advance but
the two never see each other. Nogueira and Cho fed both to BERT as one sequence and read
off a relevance score,

.. math::

   s(q, p) = w^\top\, \mathrm{BERT}([q; p]) .

That costs a full pass per pair, so a cheap search first picks the candidates. The two
stages remain the standard design: the first sets a ceiling, the second orders what it finds.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Who beat whom
# -------------
# Each report names four players and two results, and eight reports share the same words in a
# different order. Only one says that the queried player won. BM25 ignores order, so it finds
# the group of eight and picks among them by chance. The cross-encoder is trained on other
# groups.

task = tl.match_reports(100, seed=1)
first = tl.sparse_search(tl.build_index(task.corpus), task.query_terms(), k=50)
model = tl.train_cross_encoder(steps=400, seed=0)
print("query:", " ".join(task.query_terms()[0]))
print("parameters:", model.num_parameters())


def success_at_1(result):
    return float(tl.success_at_k(result.ids, task.targets, (1,)).success[0])


bm25 = success_at_1(first)
print(f"BM25 success@1 = {bm25:.2f}")
assert bm25 < 0.3

# %%
# How deep to re-rank
# -------------------
# At depth :math:`k` the second stage cannot beat the first stage's success@\ :math:`k`. At
# depth 8 it nearly reaches it. Going deeper costs more and helps nothing here: the model
# never saw unrelated reports in training and sometimes prefers one.

depths = (1, 2, 4, 8, 16, 50)
ceiling = [float(tl.success_at_k(first.ids, task.targets, (k,)).success[0]) for k in depths]
second = [success_at_1(tl.rerank(model, task, first, depth=k)) for k in depths]
for k, c, s in zip(depths, ceiling, second, strict=True):
    print(f"depth {k:2d}: ceiling {c:.2f}, re-ranked success@1 {s:.2f}")
assert second[3] > 0.9
assert all(s <= c + 1e-9 for s, c in zip(second, ceiling, strict=True))
assert second[-1] < second[3]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_rates({"BM25": bm25, "BM25 +\ncross-encoder": second[3]}, ylabel="success@1", ax=axes[0])
axes[0].axhline(1 / 8, color="0.5", ls="--", lw=1)
axes[0].set_title("Dashed: a guess among eight")
axes[1].plot(depths, ceiling, "s--", color="0.5", label="ceiling: BM25 success@depth")
axes[1].plot(depths, second, "o-", label="re-ranked success@1")
axes[1].set_xscale("log", base=2)
axes[1].set_xticks(depths, [str(k) for k in depths])
axes[1].set_xlabel("re-ranking depth")
axes[1].set_title("The first stage sets the ceiling")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A bi-encoder scores a passage with one dot product of 32 numbers; the cross-encoder takes
# about 150,000 multiply-adds per pair. For a million passages, compare the cost per query of
# the bi-encoder, of the cross-encoder on everything, and of the two stages at depth 100.
#
# A worked solution is in :doc:`/exercises/tools`.
