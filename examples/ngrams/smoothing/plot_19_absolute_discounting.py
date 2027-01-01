r"""
Ney, Essen and Kneser's absolute discounting (1994)
===================================================

Good-Turing gives every count its own correction, but the corrections are
nearly all the same size: a count of 2, 3 or 9 loses a bit under one. Ney, Essen
and Kneser subtracted one constant :math:`D` from every seen n-gram and gave what
it frees to the lower order, with :math:`T(h)` the number of distinct words seen
after :math:`h`:

.. math::

   P(w \mid h) = \frac{\max(c(hw) - D, 0)}{c(h)} + \frac{D\,T(h)}{c(h)}\,P(w \mid h'),
   \qquad D = \frac{N_1}{N_1 + 2 N_2}.

Kneser-Ney smoothing is this model with one change to the lower order.
"""

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text

ng = generativeaikit.ngrams
words = text.words(generativeaikit.datasets.shakespeare("train"))
vocab = text.build_vocabulary(words, min_count=2)
train = vocab.encode(words)
val = vocab.encode(text.words(generativeaikit.datasets.shakespeare("val")))
V = len(vocab)

# %%
# How much is a count worth?
# --------------------------
# Deal the training text into two halves, 1,000 words at a time. For the bigrams
# seen :math:`r` times in one half, count how often they occur in the other. The
# average falls short of :math:`r` by about one, whether :math:`r` is 2 or 7.

side = (np.arange(len(train)) // 1000) % 2
first = ng.count_ngrams(train[side == 0], 2, V).tables[1]
second = ng.count_ngrams(train[side == 1], 2, V).tables[1]
again = ng.lookup(second, first.keys)
r = np.arange(1, 8)
kept = np.array([again[first.counts == c].mean() for c in r])
spread = np.array([again[first.counts == c].std() / np.sqrt((first.counts == c).sum()) for c in r])
n = first.counts_of_counts(2)
D = n[1] / (n[1] + 2 * n[2])
for c, m in zip(r, kept, strict=True):
    print(f"seen {c} times: {m:.2f} in the other half, lost {c - m:.2f}")
print(f"D from the counts of counts: {D:.2f}")
assert np.all((r - kept > 0.6) & (r - kept < 1.2))
assert abs((1 - kept[0]) - D) < 0.15

# %%
# The step between Katz and Kneser-Ney
# ------------------------------------
# Absolute discounting beats Katz at both orders. Swapping its lower-order counts
# for continuation counts gives Kneser-Ney, a further gain.

methods = {
    "Katz": ng.katz,
    "absolute discounting": ng.absolute_discounting,
    "Kneser-Ney": lambda ids, V, n: ng.kneser_ney(ids, V, n, modified=False),
}
pp = {m: [ng.perplexity(f(train, V, n), val, start=2) for n in (2, 3)] for m, f in methods.items()}
for m, (two, three) in pp.items():
    print(f"{m:>21}: bigram {two:.1f}, trigram {three:.1f}")
assert np.all(np.diff(np.array(list(pp.values())), axis=0) < 0)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].errorbar(r, kept, 2 * spread, fmt="o", capsize=3, label="in the other half")
axes[0].plot(r, r, color="0.6", lw=1, label="no discount")
axes[0].plot(r, r - D, color="C3", label=f"r - D, D = {D:.2f}")
axes[0].set_xlabel("count r in one half")
axes[0].set_ylabel("mean count in the other half")
axes[0].set_title("Bigrams lose a near-constant amount")
axes[0].legend()
x = np.arange(2)
for i, (m, values) in enumerate(pp.items()):
    bars = axes[1].bar(x + 0.27 * (i - 1), values, 0.25, label=m, color=("0.7", "C3", "C0")[i])
    axes[1].bar_label(bars, fmt="%.0f", fontsize=8)
axes[1].set_xticks(x, ["bigram", "trigram"])
axes[1].set_ylim(0, 250)
axes[1].set_ylabel("validation perplexity")
axes[1].set_title("From Katz to Kneser-Ney")
axes[1].legend(fontsize=8)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Pass ``discount`` by hand and sweep it from 0.1 to 1 for the bigram. How close
# is the estimate :math:`N_1 / (N_1 + 2 N_2)`, which never looks at validation
# data, to the best value?
#
# A worked solution is in :doc:`/exercises/ngrams`.
