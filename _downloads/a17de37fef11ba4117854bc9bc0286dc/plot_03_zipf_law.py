r"""
Zipf's law of word frequencies (1949)
=====================================

George Kingsley Zipf observed that if words are ranked by frequency, the
frequency of the word at rank :math:`r` falls roughly as :math:`C / r^s`
with :math:`s \approx 1`. A few words are very common and most are rare:
however much text is counted, new words keep appearing. This long tail is
why every n-gram model needs smoothing.

Fit the law to the words of Shakespeare.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text
from generativeaikit.ngrams.visualizers import plots

ng = generativeaikit.ngrams
tokens = text.words(generativeaikit.datasets.shakespeare())
vocab = text.build_vocabulary(tokens)
ids = vocab.encode(tokens)

# %%
# Rank and frequency
# ------------------
# Fit the exponent by least squares on log-log axes over ranks 10 to 1000,
# away from the function words at the top and the singletons at the bottom.

freqs = ng.rank_frequency(ids)
fit = ng.zipf_fit(freqs, min_rank=10, max_rank=1000)
print(f"{len(tokens)} tokens, {len(freqs)} types, exponent s = {fit.exponent:.3f}")
top = [vocab.tokens[i] for i in np.argsort(-np.bincount(ids))[:10]]
print("most frequent:", top)
singletons = int((freqs == 1).sum())
print(f"{singletons} words ({singletons / len(freqs):.0%} of types) occur once")
assert 0.8 < fit.exponent < 1.2
assert singletons > 0.3 * len(freqs)

fig, ax = plt.subplots(figsize=(5, 4))
plots.plot_rank_frequency(fit, ax=ax)
ax.set_title("Zipf's law in Shakespeare")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Heaps' law is the companion of Zipf's: the number of distinct words in the
# first :math:`N` tokens grows like :math:`K N^\beta`. Measure the vocabulary
# size at ten prefix lengths and fit :math:`\beta`.
#
# A worked solution is in :doc:`/exercises/ngrams`.
