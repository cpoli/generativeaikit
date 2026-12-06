r"""
Kneser-Ney smoothing (1995)
===========================

Reinhard Kneser and Hermann Ney noticed that the lower-order model is only
used when the full context fails, so it should not predict how often a word
occurs but in how many different contexts it occurs. Their lower order uses
continuation counts :math:`N_{1+}(\bullet w)`, the number of distinct words
seen before :math:`w`, and an absolute discount :math:`D`:

.. math::

   P(w \mid h) = \frac{\max(c(hw) - D, 0)}{c(h)}
   + \frac{D\, N_{1+}(h \bullet)}{c(h)}\, P_{\text{cont}}(w \mid h'),
   \qquad P_{\text{cont}}(w) = \frac{N_{1+}(\bullet w)}{N_{1+}(\bullet \bullet)}.

Find the words whose frequency misleads a backoff model, then score the
interpolated Kneser-Ney trigram.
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
# Frequency against continuation
# ------------------------------
# Stage directions like "exeunt" are frequent but almost always follow a
# full stop; words like "against" and "without" follow many different words. As a
# backoff guess after an unfamiliar context, the continuation probability is
# the better estimate.

bigrams = ng.count_ngrams(train, 2, V).tables[1]
cont = ng.continuation_table(bigrams, V)
freq = np.bincount(train, minlength=V) / len(train)
p_cont = np.zeros(V)
p_cont[cont.keys] = cont.counts / cont.counts.sum()
frequent = np.flatnonzero(np.bincount(train, minlength=V) >= 50)
ratio = p_cont[frequent] / freq[frequent]
order = np.argsort(ratio)
for i in np.concatenate([frequent[order[:4]], frequent[order[-4:]]]):
    print(f"{vocab.tokens[i]:>12}: P(w) = {freq[i]:.4f}, P_cont(w) = {p_cont[i]:.4f}")
assert np.min(ratio) < 0.1 and np.max(ratio) > 2

# %%
# Kneser-Ney among the other methods
# ----------------------------------
# With one discount per order (Kneser and Ney's original), interpolated KN
# beats every earlier method at every training size.

kn = ng.kneser_ney(train, V, 3, modified=False)
n = bigrams.counts_of_counts(2)
print(f"bigram discount D = N1 / (N1 + 2 N2) = {n[1] / (n[1] + 2 * n[2]):.3f}")
cmp = ng.compare_smoothing(train, val, V, 3, fractions=(0.1, 0.3, 1.0))
row = cmp.methods.index("Kneser-Ney")
earlier = [cmp.methods.index(m) for m in ("Good-Turing", "Jelinek-Mercer", "Katz")]
assert np.all(cmp.perplexity[row] < cmp.perplexity[earlier])
assert abs(ng.perplexity(kn, val) - cmp.perplexity[row, -1]) < 1e-6
print(f"Kneser-Ney trigram: {cmp.perplexity[row, -1]:.1f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].loglog(freq[frequent], p_cont[frequent], ".", alpha=0.5)
axes[0].axline((1e-4, 1e-4), (1e-2, 1e-2), color="0.6", lw=1)
axes[0].set_xlabel("unigram probability")
axes[0].set_ylabel("continuation probability")
axes[0].set_title("Words seen at least 50 times")
plots.plot_smoothing_comparison(cmp, ax=axes[1])
axes[1].set_title("Trigram perplexity on validation")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Build a Katz-style backoff model that uses continuation counts as its
# lower order, or simply compare ``kneser_ney`` with an interpolated model
# whose lower order is the plain unigram (``jelinek_mercer`` with order 2).
# How much of KN's gain comes from the continuation counts?
#
# A worked solution is in :doc:`/exercises/ngrams`.
