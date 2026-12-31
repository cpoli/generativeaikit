r"""
Relevance feedback: Rocchio (1971) and HyDE (2022)
==================================================

Searchers and authors use different words for the same thing. Rocchio let the searcher mark
a few results, then moved the query towards the relevant ones and away from the rest,

.. math::

   q' = \alpha q + \frac{\beta}{|R|} \sum_{d \in R} d - \frac{\gamma}{|S|} \sum_{d \in S} d .

HyDE (Gao et al.) needs no marks: a language model writes documents that would answer the
query, and their average with the query searches for real ones. Here the writer is a
simulation that knows the right topic with a set probability.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools


def feedback(task, scores, judged=True, k=10):
    """Rocchio on the top k, using the user's marks or assuming that all are relevant."""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    relevant = task.relevant()
    out = []
    for q, ids, rel in zip(task.queries, top, relevant, strict=True):
        good = rel[ids] if judged else np.ones(k, dtype=bool)
        out.append(tl.rocchio(q, task.documents[ids[good]], task.documents[ids[~good]]))
    seen = np.zeros_like(relevant)
    np.put_along_axis(seen, top, True, axis=1)
    return np.array(out) @ task.documents.T, seen


# %%
# Marking ten results
# -------------------
# Nine query words in ten are ones that documents do not use. Ten marks teach the query the
# documents' vocabulary. The fair score leaves out the ten documents already seen, since
# ranking those first again would help nobody.

task = tl.vocabulary_gap_task(gap=0.9, seed=0)
relevant = task.relevant()
base = task.queries @ task.documents.T
after, seen = feedback(task, base)
unseen_before = tl.precision_at_k(base, relevant, seen=seen).mean()
unseen_after = tl.precision_at_k(after, relevant, seen=seen).mean()
print(f"precision@10 on unseen documents: {unseen_before:.2f} -> {unseen_after:.2f}")
assert unseen_before < 0.6 and unseen_after > 0.95

# %%
# No word in common
# -----------------
# With no shared words the first search finds next to nothing. Assuming its top ten are
# relevant (pseudo-feedback) reinforces noise. HyDE works, as far as the writer knows the
# subject: its precision follows the probability that the writer picks the right topic.

hard = tl.vocabulary_gap_task(gap=1.0, seed=0)
rel = hard.relevant()
first = hard.queries @ hard.documents.T


def hyde_precision(p_know):
    written = tl.hypothetical_documents(hard, p_know=p_know, seed=0)
    q = np.array([tl.hyde(a, b) for a, b in zip(hard.queries, written, strict=True)])
    return float(tl.precision_at_k(q @ hard.documents.T, rel).mean())


rates = {
    "query": float(tl.precision_at_k(first, rel).mean()),
    "pseudo-\nfeedback": float(
        tl.precision_at_k(feedback(hard, first, judged=False)[0], rel).mean()
    ),
    "HyDE": hyde_precision(0.9),
}
know = (0.0, 0.25, 0.5, 0.75, 1.0)
curve = [hyde_precision(p) for p in know]
for name, r in rates.items():
    print(name.replace("\n", ""), f"precision@10 = {r:.2f}")
assert rates["query"] < 0.1 and rates["pseudo-\nfeedback"] < 0.1
assert rates["HyDE"] > 0.8
assert curve[0] < 0.1 and curve[-1] > 0.95

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_rates(rates, ylabel="precision@10, no shared words", ax=axes[0])
axes[1].plot(know, curve, "o-", label="HyDE")
axes[1].axhline(rates["query"], color="0.5", ls="--", label="query alone")
axes[1].set_xlabel("probability that the writer knows the topic")
axes[1].set_ylabel("precision@10")
axes[1].set_title("HyDE is as good as its writer")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A query is the unit vector :math:`(1, 0)` and the relevant documents are all
# :math:`(0, 1)`. After feedback with :math:`\alpha = 1`, at what angle to the documents
# does the new query point, as a function of :math:`\beta`? Which :math:`\beta` brings it
# within 10 degrees?
#
# A worked solution is in :doc:`/exercises/tools`.
