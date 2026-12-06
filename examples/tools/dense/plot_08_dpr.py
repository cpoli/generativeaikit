r"""
Dense passage retrieval (2020)
==============================

Karpukhin et al. replaced BM25 in open-domain question answering with two encoders,
:math:`E_Q` and :math:`E_P`, scored by an inner product and trained so each question
beats the other passages in its batch,

.. math::

   \mathcal{L} = -\log \frac{\exp(E_Q(q_i)^\top E_P(p_i) / \tau)}
   {\sum_{j=1}^{B} \exp(E_Q(q_i)^\top E_P(p_j) / \tau)}.

Here the passages are Shakespeare, and a query is four of a passage's words, each
swapped with probability ``replace`` for a "synonym", a token the passages never
contain. BM25 cannot match a synonym; a dense encoder can learn that it means the word.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.utils import shakespeare_passages
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools


def bm25_ids(pairs, k):
    """BM25 over the word ids of the test passages, the ids written as strings."""
    docs = tuple(tuple(str(i) for i in row if i > 1) for row in pairs.passages)
    index = tl.build_index(tl.Corpus(tuple(" ".join(d) for d in docs), docs))
    queries = [tuple(str(i) for i in row) for row in pairs.queries]
    return tl.sparse_search(index, queries, k=k).ids


def split(p, lo, hi):
    return tl.QueryPassagePairs(
        p.queries[lo:hi], p.passages[lo:hi], p.query_terms[lo:hi], p.n_vocab
    )


# %%
# The lexical gap
# ---------------
# 1000 training pairs, 200 test pairs over passages the encoder never saw.

corpus = shakespeare_passages()
ks = (1, 2, 5, 10)
curves, models = {}, {}
for replace in (0.0, 1.0):
    pairs = tl.lexical_gap_pairs(corpus, 1200, replace=replace, max_vocab=200, seed=0)
    train, test = split(pairs, 0, 1000), split(pairs, 1000, 1200)
    model = tl.DualEncoder(pairs.n_vocab, dim=16, seed=0)
    tl.train_retriever(model, train, steps=300, batch=64, seed=0)
    models[replace] = (model, pairs)
    dpr = tl.dense_search(model, test.queries, test.passages, k=10)
    truth = np.arange(200)
    curves[f"BM25, replace {replace:g}"] = tl.success_at_k(bm25_ids(test, 10), truth, ks).success
    curves[f"DPR, replace {replace:g}"] = tl.success_at_k(dpr.ids, truth, ks).success
print(f"{model.num_parameters()} parameters")
for name, s in curves.items():
    print(f"{name:18s} success@1 {s[0]:.3f}  @10 {s[-1]:.3f}")
assert (
    curves["BM25, replace 1"][-1] <= 10 / 200
)  # chance: nothing matches and curves["DPR, replace 1"][-1] > 0.7
assert curves["BM25, replace 0"][0] > curves["DPR, replace 0"][0]

# %%
# What the encoder learned
# ------------------------
# A word's synonym is the id ``w + n_vocab``. Encode each synonym alone as a query and
# each word alone as a passage: after training on fully swapped queries, a synonym's
# nearest word is often its own, out of every word the queries used.

model, pairs = models[1.0]
words = np.unique(pairs.queries[:1000] - pairs.n_vocab)
with generativeaikit.neural.no_grad():
    S = model.score((words + pairs.n_vocab)[:, None], words[:, None]).data
top1 = (S.argmax(1) == np.arange(len(words))).mean()
print(
    f"{len(words)} words: synonym -> own word at rank 1 for {top1:.2f}",
    f"(chance {1 / len(words):.3f})",
)
assert top1 > 0.5

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_recall_at_k(ks, curves, ax=ax)
ax.set_ylabel("success@k on held-out passages")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The in-batch loss gives each query :math:`B - 1` negatives. Train with ``batch=8``
# and ``batch=128`` for the same number of steps and compare success@1; explain the
# difference in terms of the loss.
#
# A worked solution is in :doc:`/exercises/tools`.
