r"""
BERTScore (2019)
================

Zhang, Kishore, Wu, Weinberger and Artzi replaced exact n-gram matches with
cosine similarity between contextual token embeddings. Each candidate token
is matched greedily to its most similar reference token,

.. math::

   R = \frac{1}{|x|}\sum_{x_i \in x} \max_{\hat x_j \in \hat x} x_i^\top \hat x_j, \quad
   P = \frac{1}{|\hat x|}\sum_{\hat x_j \in \hat x} \max_{x_i \in x} x_i^\top \hat x_j,

optionally weighting each token by its inverse document frequency.

Here BERT is replaced by small PPMI–SVD word vectors trained on Shakespeare,
with an optional mixing of neighbouring vectors as a stand-in for context.
Synonyms that BLEU scores as misses now earn partial credit.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import words
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
emb = ev.cooccurrence_embeddings(generativeaikit.datasets.shakespeare("train")[:300000], 400, 24)
reference = words("the king is dead")
candidates = {
    "lord": words("the lord is dead"),
    "same": words("the king is dead"),
    "unrelated": words("come hither my good fellow"),
}

# %%
# Greedy matching
# ---------------

scores = {n: ev.bertscore(c, reference, emb) for n, c in candidates.items()}
for n, s in scores.items():
    uni = ev.rouge_n(candidates[n], reference, 1).f
    print(f"{n:>9}: BERTScore F1 {s.f1:.3f}   unigram F1 {uni:.3f}")
assert abs(scores["same"].f1 - 1) < 1e-12
assert scores["unrelated"].f1 < scores["lord"].f1 < 1

# %%
# An independent check
# --------------------
# Recompute precision and recall from the raw unit vectors.

idx = emb.index()
c_vec = emb.vectors[[idx[w] for w in candidates["lord"]]]
r_vec = emb.vectors[[idx[w] for w in reference]]
sim = c_vec @ r_vec.T
assert np.allclose(sim, scores["lord"].similarity)
assert abs(sim.max(1).mean() - scores["lord"].precision) < 1e-12
assert abs(sim.max(0).mean() - scores["lord"].recall) < 1e-12

fig, ax = plt.subplots(figsize=(4.5, 4))
plots.plot_similarity_matrix(scores["lord"].similarity, candidates["lord"], reference, ax=ax)
ax.set_title(f"cosine similarity, F1 = {scores['lord'].f1:.2f}")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Weight tokens by ``ev.idf_weights`` computed over the lines of the
# training text. How does down-weighting "the" and "is" change the F1 of the
# "lord" candidate?
#
# A worked solution is in :doc:`/exercises/evaluation`.
