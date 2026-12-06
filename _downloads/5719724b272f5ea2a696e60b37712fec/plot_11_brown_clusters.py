r"""
Brown clustering (1992)
=======================

Peter Brown and colleagues at IBM grouped words into classes for a class
bigram model :math:`P(w_t \mid w_{t-1}) = P(w_t \mid c_t)\, P(c_t \mid c_{t-1})`.
They merged classes greedily, each time choosing the merge that loses the
least average mutual information between adjacent classes,

.. math::

   I(C_1; C_2) = \sum_{c, c'} P(c, c') \log_2 \frac{P(c, c')}{P(c)\, P(c')}.

Without any labels, the classes came out as parts of speech and semantic
groups, and Brown clusters were standard features in NLP for two decades.

Cluster Shakespeare's 1000 most frequent words into 50 classes.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text
from generativeaikit.ngrams.visualizers import plots

ng = generativeaikit.ngrams
words = text.words(generativeaikit.datasets.shakespeare("train"))
vocab = text.build_vocabulary(words, min_count=2)
train = vocab.encode(words)
val = vocab.encode(text.words(generativeaikit.datasets.shakespeare("val")))
V = len(vocab)

# %%
# Greedy merging
# --------------
# The 50 most frequent words start in their own classes; each further word
# gets a new class, which is then merged away. The mutual information rises
# as the classes absorb more of the text.

brown = ng.brown_clusters(train, V, 50, n_words=1000)
assert brown.mutual_information[-1] > brown.mutual_information[0]
freq = np.bincount(train, minlength=V)
for name in ["king", "love", "go", "his"]:
    c = brown.clusters[vocab.encode([name])[0]]
    members = np.flatnonzero(brown.clusters == c)
    print(f"{name:>5}:", vocab.decode(members[np.argsort(-freq[members])][:12].tolist()))
# Determiners and possessives fall into one class.
det = {int(brown.clusters[i]) for i in vocab.encode(["the", "his", "your", "our", "their"])}
assert len(det) == 1

# %%
# A class bigram model
# --------------------
# Fifty classes and one emission probability per word stand in for a full
# bigram table; the class model comes within ten percent of Kneser-Ney.

cls = ng.class_bigram_model(train, brown)
pp = {
    "class bigram": ng.perplexity(cls, val),
    "KN bigram": ng.perplexity(ng.kneser_ney(train, V, 2), val),
    "KN unigram": ng.perplexity(ng.kneser_ney(train, V, 1), val, start=1),
}
for name, p in pp.items():
    print(f"{name:>12}: {p:.1f}")
assert pp["KN bigram"] < pp["class bigram"] < 1.1 * pp["KN bigram"] < pp["KN unigram"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curve(brown.mutual_information, ax=axes[0], xlabel="words added", ylabel="AMI (bits)")
axes[0].set_title("Mutual information of 50 classes")
plots.plot_perplexities(list(pp), list(pp.values()), ax=axes[1], highlight="class bigram")
axes[1].set_xlabel("validation perplexity")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# ``brown.merges`` records how the final 50 classes merge into one, the top
# of Brown's binary tree. Follow the merges and print the first eight pairs
# of classes joined, each with its three most frequent words.
#
# A worked solution is in :doc:`/exercises/ngrams`.
