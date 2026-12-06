r"""
Good-Turing frequency estimation (1953)
=======================================

I. J. Good, building on wartime work with Alan Turing, estimated how often
an event seen :math:`r` times will really occur. With :math:`N_r` the
number of distinct events seen exactly :math:`r` times in :math:`N`
observations, the adjusted count is

.. math::

   r^* = (r + 1) \frac{N_{r+1}}{N_r}, \qquad P(\text{unseen}) = \frac{N_1}{N}.

The mass taken from rare events is exactly the probability of the unseen
ones. Gale and Sampson's "simple Good-Turing" smooths :math:`N_r` with a
line on log-log axes before applying the formula.

Check the adjusted counts of Shakespeare's word bigrams against held-out
counts, then score a Good-Turing trigram model.
"""

# %%
import matplotlib.pyplot as plt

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
# Adjusted counts against held-out counts
# ---------------------------------------
# Split the training words into two halves of interleaved 200-word blocks, so
# both halves cover the same plays. A bigram seen ``r`` times in the first
# half occurs on average about ``r*`` times, not ``r`` times, in the second:
# the test Church and Gale used in 1991.

blocks = train[: len(train) // 400 * 400].reshape(-1, 200)
a, b = blocks[0::2].ravel(), blocks[1::2].ravel()
first = ng.count_ngrams(a, 2, V).tables[1]
second = ng.count_ngrams(b, 2, V).tables[1]
est = ng.good_turing(first.counts)
held = ng.lookup(second, first.keys)
for r, r_star in zip(est.r[:5], est.r_star[:5], strict=True):
    observed = held[first.counts == r].mean()
    print(f"r = {r}: Good-Turing r* = {r_star:.3f}, held-out mean = {observed:.3f}")
    assert abs(r_star - observed) < 0.1
seen = ng.lookup(first, ng.encode_ngrams(ng.windows(b, 2), V)) > 0
unseen_mass = 1 - seen.mean()
print(f"P(unseen bigram): Good-Turing {est.p0:.3f}, held-out {unseen_mass:.3f}")
assert abs(est.p0 - unseen_mass) < 0.02

# %%
# Good-Turing against the other smoothing methods
# -----------------------------------------------
# Every method of this gallery, as trigram models scored on the validation
# words at 10%, 30% and 100% of the training data. Good-Turing fixes the
# counts but still backs off to nothing: an unseen trigram gets the same
# share of the unseen mass whatever its words.

cmp = ng.compare_smoothing(train, val, V, 3, fractions=(0.1, 0.3, 1.0))
for name, pp in zip(cmp.methods, cmp.perplexity[:, -1], strict=True):
    print(f"{name:>20}: {pp:7.1f}")
gt = cmp.methods.index("Good-Turing")
assert cmp.perplexity[gt, -1] < cmp.perplexity[cmp.methods.index("add-0.01"), -1]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_good_turing(est, ax=axes[0])
axes[0].set_title("Simple Good-Turing on word bigrams")
plots.plot_smoothing_comparison(cmp, ax=axes[1])
axes[1].set_title("Trigram perplexity on validation")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Good and Turing's raw estimate uses :math:`N_{r+1}` directly, which is zero
# for large :math:`r`. Compute the raw :math:`r^*` for :math:`r = 1, \dots, 30`
# from ``first.counts_of_counts(31)`` and find the first :math:`r` where it
# breaks down.
#
# A worked solution is in :doc:`/exercises/ngrams`.
