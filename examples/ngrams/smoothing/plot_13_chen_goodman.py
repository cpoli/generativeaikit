r"""
Chen and Goodman's modified Kneser-Ney (1996)
=============================================

Stanley Chen and Joshua Goodman compared every smoothing method of the day
on corpora of many sizes and found interpolated Kneser-Ney best. Their
modified version uses three discounts per order, for n-grams seen once,
twice and three or more times, set from the counts of counts:

.. math::

   Y = \frac{N_1}{N_1 + 2 N_2}, \qquad
   D_r = r - (r + 1)\, Y \frac{N_{r+1}}{N_r}, \quad r = 1, 2, 3.

It remained the strongest n-gram model until neural language models, and is
the default in tools like KenLM.

Repeat their comparison on Shakespeare at three training sizes.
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
# Three discounts per order
# -------------------------
# The discounts grow with the count but stay below it, and n-grams seen
# three or more times lose more than one seen once.

tables = ng.count_ngrams(train, 3, V).tables
for n, table in enumerate(tables[1:], start=2):
    print(f"order {n}: D1, D2, D3+ = {np.round(ng.kneser_ney_discounts(table), 3)}")
D = ng.kneser_ney_discounts(tables[2])
assert np.all(np.diff(D) > 0) and np.all(D < [1, 2, 3])

# %%
# The comparison
# --------------
# Modified Kneser-Ney is best at every training size, as in Chen and
# Goodman's study, and the ranking of the others matches theirs.

cmp = ng.compare_smoothing(train, val, V, 3, fractions=(0.1, 0.3, 1.0))
for name, row in zip(cmp.methods, cmp.perplexity, strict=True):
    print(f"{name:>20}: " + "  ".join(f"{p:7.1f}" for p in row))
best = cmp.methods.index("modified Kneser-Ney")
assert np.all(np.argmin(cmp.perplexity, axis=0) == best)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_smoothing_comparison(cmp, ax=axes[0])
axes[0].set_title("Trigram perplexity on validation")
plots.plot_perplexities(cmp.methods, cmp.perplexity[:, -1], ax=axes[1], highlight=cmp.methods[best])
axes[1].set_xscale("log")
axes[1].set_xlabel("perplexity on the full training set")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Chen and Goodman also plotted the difference from a baseline against the
# training size. Compute modified KN minus Katz, in bits per word, at five
# training fractions. Does the gap grow or shrink with more data?
#
# A worked solution is in :doc:`/exercises/ngrams`.
